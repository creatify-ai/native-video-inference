"""A five-archive declaration must match native preload execution exactly."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import core_infra.runtime.native_weights as native_weights
from core_infra.runtime.native_weights import NativeModelProtocol, NativePreloadComponent, NativePreloadPlan, NativeWeightBackend, WeightRequirements
from core_infra.runtime.weight_prefetch import DecodeWindow, ModelKey, Ticket, WeightPrefetchBroker


POLICY = (24, 32 << 20, 4, 1664 << 20)
POLICY_FIELDS = ('workers', 'chunk_bytes', 'pinned_slots', 'budget_bytes')
NAMES = ('wav2vec', 't5', 'clip', 'vae', 'dit')


def declaration():
    # Small synthetic archives exercise the same five-component dependency
    # shape without substituting fake inventories for a real model integration.
    return NativePreloadPlan(tuple(NativePreloadComponent(name, int(name == 'dit'), index+2,
        (index+2)*8, str(index+1)*64, POLICY,
        ('dit',) if name == 'dit' else ('encoder', 'decoder') if name == 'vae' else ('encoder',))
        for index, name in enumerate(NAMES)))


def receipt(plan, *, operation='prefetch', reuse=False):
    rows = []
    for component in plan.components:
        row = dict(name=component.name, priority=component.priority, tensor_count=component.tensor_count,
            payload_bytes=component.payload_bytes, manifest_sha256=component.manifest_sha256,
            reader_policy=dict(zip(POLICY_FIELDS, component.reader_policy)), device_uuid='GPU-0', host_ready=True,
            verified_tensor_count=component.tensor_count, verified_payload_bytes=component.payload_bytes)
        if operation == 'prefetch':
            for suffix, count in (('tensor_count', component.tensor_count), ('payload_bytes', component.payload_bytes)):
                row.update({f'resident_{suffix}':count, f'uploaded_{suffix}':0 if reuse else count,
                            f'reused_{suffix}':count if reuse else 0})
            row['copy_complete'] = True
        rows.append(row)
    return dict(owner_pid=123, owner_instance='same-lifetime', device_uuid='GPU-0', host_pinned_bytes=160,
        host_ready=True, request_id='next', recipe_sha256='a'*64, generation=1,
        copy_complete=True, payload_verified=True, gpu_prepare_complete=True,
        reader_policy=dict(zip(POLICY_FIELDS, POLICY)),
        device_bytes_uploaded=0 if operation == 'warm' or reuse else 160,
        preload_inventory=dict(schema='native-preload-inventory-v1', components=rows,
            dispatch_order=[] if reuse else list(NAMES)))


def backend_fixture(tmp_path, *, plan_callback=None, missing_declaration=False):
    plan = declaration()
    state = dict(disposed=False, complete=True, warm_calls=0, evictions=0, plan_calls=0)
    class Owner:
        identity = dict(owner_pid=123, owner_instance='same-lifetime', device_uuid='GPU-0',
                        devices=[dict(owner_pid=123, owner_instance='same-lifetime', device_uuid='GPU-0')])
        directory = tmp_path
        socket_paths = {'dit':tmp_path/'unused.sock'}
        warm_reply = receipt(plan, operation='warm')
        copy_reply = receipt(plan)
        def observe(self):pass
        def verify_identity(self, value):
            if any(value.get(k) != self.identity[k] for k in ('owner_pid', 'owner_instance', 'device_uuid')):
                raise RuntimeError('native owner changed')
        def rpc(self, command, checkpoint=lambda: None):
            checkpoint()
            operation = json.loads(command[-1])['op']
            if operation == 'warm':state['warm_calls'] += 1;return deepcopy(self.warm_reply)
            assert operation == 'evict'
            state['evictions'] += 1
            return {k:self.identity[k] for k in ('owner_pid', 'owner_instance', 'device_uuid')}
    def lookup_plan(ticket):
        state['plan_calls'] += 1
        assert not state['disposed'], 'late declaration lookup after ticket disposal'
        return plan_callback(ticket) if plan_callback is not None else plan
    def selection(ticket):
        assert not state['disposed'], 'late payload lookup after ticket disposal'
        return dict(profile='five-small-archives')
    owner = Owner()
    protocol = NativeModelProtocol('synthetic-archive-loader', 1, NAMES, frozenset(), ('host_ready',), True)
    backend = NativeWeightBackend.standard(owner, 'synthetic-archives',
        requirements=WeightRequirements(160, pinned_host_bytes=200), payload=selection, protocol=protocol,
        preload_plan=None if missing_declaration else lookup_plan)
    ticket = Ticket('next', ModelKey('synthetic-archives', 'revision', 'a'*64))
    adapter = SimpleNamespace(windows={}, startup=lambda: [ticket])
    return backend, owner, ticket, plan, adapter, state


def dual_fixture(tmp_path):
    backend,owner,ticket,plan,adapter,state=backend_fixture(tmp_path)
    peer=(replace(plan.components[-1],payload_bytes=48,tensor_count=6),)
    dual=replace(plan,peers=(peer,))
    backend.protocol=replace(backend.protocol,world_size=2)
    owner.identity=deepcopy(owner.identity)
    owner.identity['devices'].append(dict(owner_pid=124,owner_instance='peer-lifetime',device_uuid='GPU-1'))
    first=receipt(plan);second=receipt(NativePreloadPlan(peer))
    second['device_uuid']='GPU-1'
    second['preload_inventory']['dispatch_order']=['dit']
    for row in second['preload_inventory']['components']:row['device_uuid']='GPU-1'
    second['device_bytes_uploaded']=48
    value=deepcopy(first)
    value.update(rank_receipts=[first,second],all_ranks_completed=True,device_bytes_uploaded=208)
    return backend,dual,value


def test_dual_preload_verifies_different_physical_rank_inventories(tmp_path):
    backend,plan,value=dual_fixture(tmp_path)
    backend.verify_preload_inventory(value,'prefetch',plan)


def test_dual_host_warm_requires_the_declared_loader_marker_on_the_peer(tmp_path):
    backend,plan,value=dual_fixture(tmp_path)
    backend.observe_receipt(value,operation='warm',expected_plan=plan)
    value['rank_receipts'][1]['host_ready']=False
    with pytest.raises(RuntimeError,match='loader path on every rank'):
        backend.observe_receipt(value,operation='warm',expected_plan=plan)


@pytest.mark.parametrize('mutation',['missing-rank','not-completed','uuid','count','bytes','host','priority','upload','aggregate','primary'])
def test_dual_preload_rejects_unverified_peer_instead_of_accepting_rank_zero(tmp_path,mutation):
    backend,plan,value=dual_fixture(tmp_path)
    peer=value['rank_receipts'][1];row=peer['preload_inventory']['components'][0]
    if mutation=='missing-rank':value['rank_receipts'].pop()
    elif mutation=='not-completed':value['all_ranks_completed']=False
    elif mutation=='uuid':peer['device_uuid']='GPU-0'
    elif mutation=='count':row['tensor_count']+=1
    elif mutation=='bytes':row['verified_payload_bytes']-=1
    elif mutation=='host':row['host_ready']=False
    elif mutation=='priority':row['priority']=0
    elif mutation=='upload':peer['device_bytes_uploaded']=0
    elif mutation=='aggregate':value['device_bytes_uploaded']=160
    elif mutation=='primary':value['preload_inventory']['components'][0]['payload_bytes']+=1
    with pytest.raises(RuntimeError):backend.verify_preload_inventory(value,'prefetch',plan)


def install_native_client(monkeypatch, owner, state):
    class Client:
        def __init__(self, socket_path, command, path):
            request = json.loads(command[-1])
            assert request['op'] == 'prefetch'
            value = deepcopy(owner.copy_reply)
            value.update(request_id=request['request_id'], recipe_sha256='a'*64)
            path.write_text(json.dumps(dict(ok=True, details=value)))
        def poll(self):return 0 if state['complete'] else None
        def close(self):pass
    monkeypatch.setattr(native_weights, 'NativeControlClient', Client)


def test_registration_requires_a_sealed_preload_declaration(tmp_path):
    backend, _, _, _, adapter, _ = backend_fixture(tmp_path, missing_declaration=True)
    with pytest.raises(TypeError, match='declare their preload plan'):backend.validate_registration(adapter)
    backend, _, _, _, adapter, _ = backend_fixture(tmp_path)
    backend.validate_registration(adapter)
    backend._preload_plan = lambda _: declaration()
    with pytest.raises(TypeError, match='sealed standard'):backend.validate_registration(adapter)


@pytest.mark.parametrize('invalid', ['not-a-plan', 'missing-component', 'extra-component'])
def test_declaration_must_cover_the_registered_components_exactly(tmp_path, invalid):
    plan = declaration()
    if invalid == 'not-a-plan':changed = dict(components=list(plan.components))
    elif invalid == 'missing-component':changed = NativePreloadPlan(plan.components[1:])
    else:changed = NativePreloadPlan(plan.components+(replace(plan.components[0], name='unexpected'),))
    backend, _, ticket, _, _, _ = backend_fixture(tmp_path, plan_callback=lambda _: changed)
    with pytest.raises(ValueError, match='registered model components'):backend.declared_preload(ticket)


def test_declaration_rejects_duplicate_components_and_dit_before_encoders():
    plan = declaration()
    with pytest.raises(ValueError, match='unique immutable components'):
        NativePreloadPlan(plan.components+(plan.components[0],))
    with pytest.raises(ValueError, match='encoders must have priority before DiT'):
        NativePreloadPlan(tuple(replace(c, priority=2) if c.name == 'wav2vec' else c for c in plan.components))


def test_vae_encoder_and_decoder_roles_remain_before_dit_in_the_canonical_five_component_plan():
    plan = declaration()
    vae = next(c for c in plan.components if c.name == 'vae')
    assert len(plan.components) == 5 and vae.roles == ('encoder', 'decoder') and vae.priority == 0
    with pytest.raises(ValueError, match='encoders must have priority before DiT'):
        NativePreloadPlan(tuple(replace(c, priority=2) if c.name == 'vae' else c for c in plan.components))


@pytest.mark.parametrize('mutation', [
    'missing-inventory', 'wrong-schema', 'missing-component', 'extra-component', 'duplicate-component',
    'manifest', 'tensor-count', 'payload-bytes', 'priority', 'worker', 'uuid', 'host-not-ready',
    'verified-count', 'verified-bytes', 'reversed-dispatch', 'missing-dispatch', 'duplicate-dispatch',
    'unknown-dispatch', 'incomplete-component', 'uploaded-count', 'uploaded-bytes', 'resident-count',
    'resident-bytes', 'aggregate-upload',
])
def test_native_prefetch_inventory_fails_closed_on_any_contract_mismatch(tmp_path, mutation):
    backend, _, _, plan, _, _ = backend_fixture(tmp_path)
    value = receipt(plan)
    inventory = value['preload_inventory']
    first = inventory['components'][0]
    if mutation == 'missing-inventory':value.pop('preload_inventory')
    elif mutation == 'wrong-schema':inventory['schema'] = 'unverified-inventory'
    elif mutation == 'missing-component':inventory['components'].pop()
    elif mutation == 'extra-component':inventory['components'].append({**first, 'name':'extra'})
    elif mutation == 'duplicate-component':inventory['components'][-1] = deepcopy(first)
    elif mutation == 'manifest':first['manifest_sha256'] = 'f'*64
    elif mutation == 'tensor-count':first['tensor_count'] += 1
    elif mutation == 'payload-bytes':first['payload_bytes'] += 1
    elif mutation == 'priority':first['priority'] = 1
    elif mutation == 'worker':first['reader_policy']['workers'] = 8
    elif mutation == 'uuid':first['device_uuid'] = 'GPU-foreign'
    elif mutation == 'host-not-ready':first['host_ready'] = False
    elif mutation == 'verified-count':first['verified_tensor_count'] -= 1
    elif mutation == 'verified-bytes':first['verified_payload_bytes'] -= 1
    elif mutation == 'reversed-dispatch':inventory['dispatch_order'] = ['dit', *NAMES[:-1]]
    elif mutation == 'missing-dispatch':inventory['dispatch_order'].remove('clip')
    elif mutation == 'duplicate-dispatch':inventory['dispatch_order'].append('clip')
    elif mutation == 'unknown-dispatch':inventory['dispatch_order'].append('unregistered')
    elif mutation == 'incomplete-component':first['copy_complete'] = False
    elif mutation == 'uploaded-count':first['uploaded_tensor_count'] -= 1
    elif mutation == 'uploaded-bytes':first['uploaded_payload_bytes'] -= 1
    elif mutation == 'resident-count':first['resident_tensor_count'] -= 1
    elif mutation == 'resident-bytes':first['resident_payload_bytes'] -= 1
    elif mutation == 'aggregate-upload':value['device_bytes_uploaded'] -= 1
    with pytest.raises(RuntimeError):backend.observe_receipt(value, operation='prefetch', expected_plan=plan)
    assert 'framework_protocol' not in value


@pytest.mark.parametrize('kind', ['component-policy', 'primary-policy'])
def test_the_first_warm_rejects_a_wrong_worker_count_even_if_later_receipts_would_match_it(tmp_path, kind):
    backend, owner, ticket, _, _, _ = backend_fixture(tmp_path)
    if kind == 'component-policy':
        for row in owner.warm_reply['preload_inventory']['components']:row['reader_policy']['workers'] = 8
    else:owner.warm_reply['reader_policy']['workers'] = 8
    for _ in range(2):
        with pytest.raises(RuntimeError, match='reader policy'):backend.preload(ticket, force_revalidate=True)
        assert not backend._host_readiness


@pytest.mark.parametrize('operation', ['warm', 'prefetch'])
def test_any_order_within_encoder_priority_is_accepted_and_native_order_is_retained(tmp_path, operation):
    backend, _, _, plan, _, _ = backend_fixture(tmp_path)
    value = receipt(plan, operation=operation)
    order = ['vae', 'clip', 't5', 'wav2vec', 'dit']
    value['preload_inventory']['dispatch_order'] = order
    backend.observe_receipt(value, operation=operation, expected_plan=plan)
    assert value['framework_protocol']['preload_inventory_verified'] is True
    assert value['framework_protocol']['component_order'] == order


def test_all_reused_components_allow_an_empty_dispatch_and_zero_upload(tmp_path):
    backend, _, _, plan, _, _ = backend_fixture(tmp_path)
    value = receipt(plan, reuse=True)
    backend.observe_receipt(value, operation='prefetch', expected_plan=plan)
    assert value['device_bytes_uploaded'] == 0
    assert value['framework_protocol']['component_order'] == []


@pytest.mark.parametrize('invalid_total', [160.0, False])
def test_aggregate_upload_quantity_requires_an_exact_integer_even_for_zero_reuse(tmp_path, invalid_total):
    backend, _, _, plan, _, _ = backend_fixture(tmp_path)
    value = receipt(plan, reuse=invalid_total is False)
    value['device_bytes_uploaded'] = invalid_total
    with pytest.raises(RuntimeError, match='total upload quantity'):
        backend.observe_receipt(value, operation='prefetch', expected_plan=plan)


def test_partial_upload_and_reuse_must_add_to_each_exact_inventory(tmp_path):
    backend, _, _, plan, _, _ = backend_fixture(tmp_path)
    value = receipt(plan)
    for row in value['preload_inventory']['components']:
        row['uploaded_tensor_count'] -= 1
        row['reused_tensor_count'] = 1
        row['uploaded_payload_bytes'] -= 8
        row['reused_payload_bytes'] = 8
    value['device_bytes_uploaded'] -= 5*8
    backend.observe_receipt(value, operation='prefetch', expected_plan=plan)
    value['preload_inventory']['components'][0]['reused_payload_bytes'] -= 1
    with pytest.raises(RuntimeError, match='upload/reuse quantity'):backend.observe_receipt(value, operation='prefetch', expected_plan=plan)


def test_standard_copy_with_missing_native_inventory_cannot_publish_or_adopt_ready(tmp_path, monkeypatch):
    backend, owner, ticket, _, adapter, state = backend_fixture(tmp_path)
    backend.validate_registration(adapter)
    owner.copy_reply.pop('preload_inventory')
    install_native_client(monkeypatch, owner, state)
    handle = backend.start(ticket, backend.plan(ticket), DecodeWindow('source', 123, 'GPU-0', True, 200, 0, 0, 200))
    with pytest.raises(RuntimeError, match='missing its actual preload inventory'):handle.poll()
    assert handle.ready is None
    with pytest.raises(RuntimeError, match='adoption ticket changed'):handle.adopt(ticket.request_id, handle.native_ready)
    with pytest.raises(RuntimeError, match='missing its actual preload inventory'):handle.poll()


def test_standard_copy_and_broker_adopt_only_after_complete_inventory_verification(tmp_path, monkeypatch):
    backend, owner, ticket, _, adapter, state = backend_fixture(tmp_path)
    backend.validate_registration(adapter)
    install_native_client(monkeypatch, owner, state)
    broker = WeightPrefetchBroker(123, 'GPU-0')
    broker.register(ticket.model.family, backend)
    broker.enqueue(ticket)
    assert broker.open_decode_window(DecodeWindow('source', 123, 'GPU-0', True, 200, 0, 0, 200))
    result = broker.adopt(ticket)
    assert result.status == 'ready'
    assert result.payload['framework_protocol']['preload_inventory_verified'] is True
    assert [event['event'] for event in broker.events] == ['started', 'ready', 'adopted']


def test_submitted_plan_survives_cancel_and_ticket_disposal_without_a_late_lookup(tmp_path, monkeypatch):
    backend, owner, ticket, _, _, state = backend_fixture(tmp_path)
    state['complete'] = False
    install_native_client(monkeypatch, owner, state)
    broker = WeightPrefetchBroker(123, 'GPU-0')
    broker.register(ticket.model.family, backend)
    broker.enqueue(ticket)
    assert broker.open_decode_window(DecodeWindow('source', 123, 'GPU-0', True, 200, 0, 0, 200))
    assert state['plan_calls'] == 1
    broker.cancel(ticket.request_id)
    state['disposed'] = True
    assert broker.poll() is None and broker.pending is not None and state['evictions'] == 0
    state['complete'] = True
    assert broker.poll() is None and broker.pending is None
    assert state['plan_calls'] == 1 and state['evictions'] == 1
    assert not any(event['event'] in ('ready', 'adopted') for event in broker.events)


def test_a_partial_copy_leaves_a_rank_without_its_components_an_empty_inventory(tmp_path):
    # Two GPUs, Qwen on the first only: an auxiliary-only copy uploads nothing on the second.
    backend, _, _, plan, _, _ = backend_fixture(tmp_path)
    backend.protocol = replace(backend.protocol, component_preload=True)  # as H3's: partial copies are admitted
    second = NativePreloadPlan(tuple(c for c in plan.components if c.name == 'dit'))
    empty = lambda **fields: dict(dict(gpu_prepare_complete=False, device_bytes_uploaded=0,
        preload_inventory=dict(schema='native-preload-inventory-v1', components=[], dispatch_order=[])), **fields)
    backend._verify_rank_inventory(empty(), 'prefetch', second, 'GPU-1', ())
    with pytest.raises(RuntimeError, match='total upload quantity'):
        backend._verify_rank_inventory(empty(device_bytes_uploaded=8), 'prefetch', second, 'GPU-1', ())
    for value, selected in ((empty(gpu_prepare_complete=True), ()), (empty(), ('dit',)), (empty(), None)):
        with pytest.raises(RuntimeError, match='omits or duplicates'):
            backend._verify_rank_inventory(value, 'prefetch', second, 'GPU-1', selected)
    with pytest.raises(RuntimeError, match='omits or duplicates'):
        backend._verify_rank_inventory(empty(), 'warm', second, 'GPU-1', ())
