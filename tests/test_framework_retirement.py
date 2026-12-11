"""Checked idle final-use retirement and bounded blocked-copy evidence."""
from collections import deque
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest
from core_infra.runtime.resident_service import ResidentModelService
from core_infra.runtime.weight_prefetch import CopyPlan, DecodeWindow, DecodeWindowPolicy, ModelKey, ReadyWeights, Ticket, WeightPrefetchBroker

MIB = 1 << 20
GEOMETRY = (1952, 1088, 124)


def retirement_fixture(*, required=600, primary=(1000, 700), auxiliary=(200, 200)):
    actions = []
    state = dict(free=[500*MIB, 2000*MIB], idle=True, rank_idle=True, foreign=False,
                 fail_primary=False, fail_auxiliary=False, reads=0)
    identities = [dict(owner_pid=123+i, owner_instance=f'life-{i}', device_uuid=f'GPU-{i}') for i in range(2)]
    class Owner:
        identity = {**identities[0], 'devices': identities}
        def establish_identity(self):
            state['reads'] += 1
            devices = [{**identity, 'device_free_bytes': free, 'transaction_idle': state['rank_idle']}
                       for identity, free in zip(identities, state['free'])]
            if state['foreign']:devices[1]['device_uuid'] = 'GPU-foreign'
            return {**devices[0], 'devices': devices, 'transaction_idle': state['idle'],
                    'primary_reclaimable_bytes':0}
    def discard_primary():
        actions.append('primary')
        if state['fail_primary']:raise RuntimeError('native primary release failed')
        state['free'] = [free+released*MIB for free, released in zip(state['free'], primary)]
        return dict(gpu_weights_released=True, host_cache_retained=True)
    def release_auxiliary():
        actions.append('auxiliary')
        if state['fail_auxiliary']:raise RuntimeError('native auxiliary release failed')
        state['free'] = [free+released*MIB for free, released in zip(state['free'], auxiliary)]
        return dict(weight_transfer=dict(offloaded=True, model_files_reread=False,
                    immutable_host_snapshot_reused=True, transferred_bytes=0))
    source = SimpleNamespace(family='h3', host_pinned_bytes=30, retained_host_allocation_bytes=40,
        discard_primary=discard_primary, release_auxiliary=release_auxiliary)
    target = SimpleNamespace(family='wan21', host_pinned_bytes=20,
        plan=lambda ticket: CopyPlan(ticket.model, required*MIB, 0))
    base = SimpleNamespace(closed=threading.Event(), broken=False)
    service = ResidentModelService(base, [], owner_factory=lambda *_: Owner(), host_budget_bytes=100)
    service.native_owner = Owner()
    policy = DecodeWindowPolicy(0, geometries=frozenset({GEOMETRY}),
        unavailable_families=frozenset({'h3'}), reclaimed_weights_only=True, idle_retirement=True)
    service.broker = SimpleNamespace(backends={'h3':source, 'wan21':target}, pending=None,
        events=deque(), windows={'terminal':policy})
    active = dict(ticket=Ticket('active', ModelKey('h3', 'revision', 'a'*64)), alive=True, bound=True,
        adapter=SimpleNamespace(windows={'terminal':policy}))
    successor = dict(ticket=Ticket('next', ModelKey('wan21', 'revision', 'b'*64)), alive=True, bound=True)
    service.active = active
    service.tickets = {'active':active, 'next':successor}
    return service, active, successor, policy, actions, state


def test_idle_retirement_preserves_each_physical_decoder_envelope_and_host_snapshot():
    service, active, _, policy, actions, state = retirement_fixture()
    service.retire_idle_final_weights(active, policy, GEOMETRY)
    assert actions == ['primary', 'auxiliary']
    assert active['decode_weights_released'] is True
    assert active['decode_free_reserve'] == {'GPU-0':500*MIB, 'GPU-1':2000*MIB}
    event, = service.broker.events
    assert event['event'] == 'idle_final_use_weights'
    receipt = event['receipt']
    assert receipt['schema'] == 'framework-idle-final-use-retirement-v1'
    assert receipt['primary']['host_cache_retained'] is True
    assert receipt['auxiliary']['weight_transfer']['immutable_host_snapshot_reused'] is True
    assert receipt['auxiliary']['weight_transfer']['transferred_bytes'] == 0
    assert receipt['reclaimed_copy_capacity_bytes'] == 644*MIB
    assert receipt['required_copy_bytes'] == 600*MIB
    assert receipt['devices'] == [dict(device_uuid='GPU-0', free_before_bytes=500*MIB, free_after_bytes=1700*MIB),
                                  dict(device_uuid='GPU-1', free_before_bytes=2000*MIB, free_after_bytes=2900*MIB)]
    assert service.broker.backends['h3'].host_pinned_bytes == 30
    reads = state['reads']
    service.retire_idle_final_weights(active, policy, GEOMETRY)
    assert actions == ['primary', 'auxiliary'] and state['reads'] == reads


@pytest.mark.parametrize('required,expected', [(444, ['primary']), (445, ['primary', 'auxiliary'])])
def test_auxiliary_retirement_occurs_only_after_the_256_mib_margin_requires_it(required, expected):
    service, active, _, policy, actions, _ = retirement_fixture(required=required)
    service.retire_idle_final_weights(active, policy, GEOMETRY)
    assert actions == expected
    receipt = service.broker.events[-1]['receipt']
    assert (receipt['auxiliary'] is not None) is (len(expected) == 2)


@pytest.mark.parametrize('mode', ['no-successor', 'cancelled-successor', 'same-family', 'wrong-geometry'])
def test_unselected_or_nonforeign_successors_do_not_retire_anything(mode):
    service, active, successor, policy, actions, state = retirement_fixture()
    geometry = GEOMETRY
    if mode == 'no-successor':service.tickets.pop('next')
    if mode == 'cancelled-successor':successor['alive'] = False
    if mode == 'same-family':successor['ticket'] = Ticket('next', active['ticket'].model)
    if mode == 'wrong-geometry':geometry = (1088, 1952, 124)
    service.retire_idle_final_weights(active, policy, geometry)
    assert actions == [] and state['reads'] == 0 and not service.broker.events
    assert 'decode_weights_released' not in active and 'decode_free_reserve' not in active


@pytest.mark.parametrize('mode', ['missing-policy', 'missing-envelope', 'dead-source', 'closed', 'broken', 'pending-copy',
                                 'busy-primary', 'busy-rank', 'wrong-uuid', 'primary-failure', 'auxiliary-failure', 'host-budget'])
def test_invalid_or_failed_retirement_never_publishes_a_readiness_envelope(mode):
    service, active, _, policy, actions, state = retirement_fixture()
    if mode == 'missing-policy':policy = SimpleNamespace(idle_retirement=False, reclaimed_weights_only=True)
    if mode == 'missing-envelope':policy = SimpleNamespace(idle_retirement=True, reclaimed_weights_only=False)
    if mode == 'dead-source':active['alive'] = False
    if mode == 'closed':service.closed.set()
    if mode == 'broken':service.base.broken = True
    if mode == 'pending-copy':service.broker.pending = object()
    if mode == 'busy-primary':state['idle'] = False
    if mode == 'busy-rank':state['rank_idle'] = False
    if mode == 'wrong-uuid':state['foreign'] = True
    if mode == 'primary-failure':state['fail_primary'] = True
    if mode == 'auxiliary-failure':state['fail_auxiliary'] = True
    if mode == 'host-budget':service.host_budget_bytes = 89
    with pytest.raises(RuntimeError):service.retire_idle_final_weights(active, policy, GEOMETRY)
    assert 'decode_weights_released' not in active and 'decode_free_reserve' not in active
    assert not service.broker.events
    assert actions == (['primary'] if mode == 'primary-failure' else
                       ['primary', 'auxiliary'] if mode == 'auxiliary-failure' else [])


def test_changed_physical_rank_after_release_fails_before_copy_can_be_submitted():
    service, active, _, policy, actions, state = retirement_fixture()
    original = service.broker.backends['h3'].discard_primary
    def changed_rank():
        result = original()
        state['foreign'] = True
        return result
    service.broker.backends['h3'].discard_primary = changed_rank
    with pytest.raises(RuntimeError, match='same idle physical'):
        service.retire_idle_final_weights(active, policy, GEOMETRY)
    assert actions == ['primary'] and not service.broker.events
    assert 'decode_free_reserve' not in active


def test_final_pipeline_v1_gate_retires_idle_owners_before_submission_without_a_fake_v2_exchange():
    service, active, _, _, actions, _ = retirement_fixture()
    def submit(phase, *, geometry):
        assert phase == 'terminal' and geometry == GEOMETRY
        assert actions == ['primary', 'auxiliary'] and active['decode_weights_released']
        actions.append('submitted')
        return True
    service.window = submit
    # Keep AF_UNIX socket paths short on both Linux and macOS.
    with tempfile.TemporaryDirectory(prefix='idle-gate-', dir='/tmp') as directory:
        gate = service.decode_phase_gate(Path(directory), 'terminal', geometry=GEOMETRY)
        assert gate.schema == 'native-decode-phase-gate-v1'
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(gate.path))
                client.sendall((json.dumps({k:gate.pin[k] for k in ('schema', 'token', 'stage', 'geometry')})+'\n').encode())
                assert gate.poll()
                assert json.loads(client.recv(1024)) == dict(schema=gate.schema, token=gate.token, continued=True)
            assert actions == ['primary', 'auxiliary', 'submitted']
            assert [e['event'] for e in service.broker.events] == ['idle_final_use_weights', 'decode_phase_submitted']
        finally:gate.close()


def test_direct_window_cannot_evict_idle_final_weights_outside_the_checked_pipeline_gate():
    service, _, _, _, actions, _ = retirement_fixture()
    service.broker.poll = lambda: None
    service.broker.queue = []
    service.broker.enqueue = service.broker.queue.append
    service.broker.backends['h3'].reclaim_during_decode = True
    submitted = []
    service.broker.open_window = lambda *args, **kwargs: submitted.append((args, kwargs)) or True
    started = service.window('terminal', geometry=GEOMETRY)
    assert not actions and not submitted
    assert started is False


def test_checked_retirement_submits_only_the_smallest_per_gpu_reclaimed_capacity():
    service, active, _, policy, actions, _ = retirement_fixture()
    service.retire_idle_final_weights(active, policy, GEOMETRY)
    service.broker.poll = lambda: None
    service.broker.queue = []
    service.broker.enqueue = service.broker.queue.append
    service.broker.backends['h3'].reclaim_during_decode = True
    submitted = []
    def submit(phase, budget, *, geometry):
        assert phase == 'terminal' and geometry == GEOMETRY
        assert budget.copy_capacity == 644*MIB
        assert budget.free_device_bytes-budget.decoder_reserve_bytes == 644*MIB
        assert budget.reclaimable_device_bytes == 0
        submitted.append(budget)
        return True
    service.broker.open_window = submit
    assert service.window('terminal', geometry=GEOMETRY)
    assert actions == ['primary', 'auxiliary'] and len(submitted) == 1


class ImmediateCopy:
    def __init__(self, backend, ticket):
        backend.generation += 1
        self.ready = ReadyWeights(ticket.model, 123, 'GPU-0', backend.generation, True, True, True)
    def poll(self):return self.ready
    def adopt(self, request_id, ready):return dict(request_id=request_id, copy_complete=True)
    def abandon(self):pass


class PlannedBackend:
    owner_pid, device_uuid, host_pinned_bytes = 123, 'GPU-0', 0
    def __init__(self):
        self.required, self.pinned = 100*MIB, 0
        self.gpu_prepare = False
        self.generation, self.plan_calls, self.starts = 0, 0, 0
    def plan(self, ticket):
        self.plan_calls += 1
        return CopyPlan(ticket.model, self.required, self.pinned, gpu_prepare_required=self.gpu_prepare)
    def start(self, ticket, plan, window):
        self.starts += 1
        return ImmediateCopy(self, ticket)


def broker_fixture():
    broker = WeightPrefetchBroker(123, 'GPU-0')
    backend = PlannedBackend()
    broker.register('target', backend)
    return broker, backend


def window(*, free=200, host=200):
    return DecodeWindow('source', 123, 'GPU-0', True, free*MIB, 0, 0, host*MIB)


def test_thousands_of_blocked_polls_preserve_prior_lifecycle_evidence_and_recheck_new_capacity():
    broker, backend = broker_fixture()
    first = Ticket('finished', ModelKey('target', 'revision', 'a'*64))
    broker.enqueue(first)
    assert broker.open_decode_window(window())
    assert broker.adopt(first).status == 'ready'
    assert [e['event'] for e in broker.events] == ['started', 'ready', 'adopted']
    second = Ticket('waiting', first.model)
    broker.enqueue(second)
    before = backend.plan_calls
    for i in range(5000):
        assert not broker.open_decode_window(window(free=1+i%2))
    assert backend.plan_calls-before == 5000
    assert len(broker.events) == 4
    skipped = broker.events[-1]
    assert skipped['reason'] == 'decoder_memory_reserved' and skipped['retry_count'] == 4999
    assert skipped['latest_copy_capacity_bytes'] == 2*MIB
    assert skipped['last_checked_monotonic_ns'] >= skipped['monotonic_ns']
    assert [e['event'] for e in list(broker.events)[:3]] == ['started', 'ready', 'adopted']
    assert broker.open_decode_window(window(free=100))
    assert backend.starts == 2
    assert broker.adopt(second).status == 'ready'
    assert [e['event'] for e in broker.events][-3:] == ['started', 'ready', 'adopted']


def test_distinct_blocking_reasons_keep_separate_summaries_and_do_not_suppress_a_later_start():
    broker, backend = broker_fixture()
    backend.pinned = 50*MIB
    backend.gpu_prepare = True
    ticket = Ticket('next', ModelKey('target', 'revision', 'a'*64))
    broker.enqueue(ticket)
    for current in (window(free=10), window(host=0), window()):
        for _ in range(1500):assert not broker.open_decode_window(current)
    assert [(e['reason'], e['retry_count']) for e in broker.events] == [
        ('decoder_memory_reserved',1499), ('host_memory_reserved',1499), ('gpu_preparation_not_admitted',1499)]
    assert backend.plan_calls == 4500 and backend.starts == 0
    broker.allow_gpu_prepare = True
    assert broker.open_decode_window(window())
    assert broker.adopt(ticket).status == 'ready'
    assert [e['event'] for e in broker.events][-3:] == ['started', 'ready', 'adopted']


def test_changed_plan_and_replaced_ticket_do_not_reuse_the_previous_blocked_summary():
    broker, backend = broker_fixture()
    first = Ticket('cancelled', ModelKey('target', 'revision', 'a'*64))
    broker.enqueue(first)
    assert not broker.open_decode_window(window(free=10))
    backend.required += MIB
    assert not broker.open_decode_window(window(free=10))
    broker.cancel(first.request_id)
    broker.enqueue(Ticket('replacement', first.model))
    assert not broker.open_decode_window(window(free=10))
    assert [(e['request_id'], e['device_bytes']) for e in broker.events] == [
        ('cancelled',100*MIB), ('cancelled',101*MIB), ('replacement',101*MIB)]


@pytest.mark.parametrize('target_releases', [True, False])
def test_a_decode_window_releases_the_source_auxiliary_only_when_the_target_head_would(target_releases):
    # H3 decoding before Wan or LTX: both release every foreign auxiliary (Qwen) at their serial
    # head, so the window releases it as soon as H3 has retired its DiT for this decode.
    service, active, _, _, actions, _ = retirement_fixture()
    policy = DecodeWindowPolicy(0, geometries=frozenset({GEOMETRY}), unavailable_families=frozenset({'h3'}))
    service.broker.windows = {'decode': policy}
    active['adapter'] = SimpleNamespace(windows={'decode': policy})
    service.broker.poll = lambda: None
    service.broker.queue = []
    service.broker.enqueue = service.broker.queue.append
    service.broker.backends['h3'].reclaim_during_decode = True
    service.broker.backends['wan21'].requires_idle_auxiliary_release = target_releases
    budgets = []
    service.broker.open_window = lambda phase, budget, *, geometry: budgets.append(budget) or True
    assert service.window('decode', geometry=GEOMETRY)
    released = ['auxiliary'] if target_releases else []
    assert actions == ['primary', *released]
    assert active['decode_weights_released'] is True
    assert active.get('decode_auxiliary_released', False) is target_releases
    # The smaller GPU's free memory: 500 MiB + its primary (1000) and, when released, its auxiliary (200).
    assert budgets[0].free_device_bytes == (1700 if target_releases else 1500)*MIB
    assert [e['event'] for e in service.broker.events].count('decode_auxiliary_released') == int(target_releases)
    assert service.window('decode', geometry=GEOMETRY)  # a later poll releases nothing again
    assert actions == ['primary', *released]
