"""Terminal retirement and capacity-bounded component prefetch contracts."""
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace

import pytest
from core_infra.runtime.phase_gate import DecodePhaseGate
from core_infra.runtime.native_weights import NativeModelProtocol, NativeWeightBackend, WeightRequirements,NativePreloadPlan,NativePreloadComponent
from core_infra.runtime.weight_prefetch import DecodeWindow, DecodeWindowPolicy, ModelKey, Ticket, WeightPrefetchBroker


@pytest.fixture
def short_path():
    # Keep AF_UNIX socket paths short on both Linux and macOS.
    with tempfile.TemporaryDirectory(prefix='switch-gate-', dir='/tmp') as directory:
        yield Path(directory)


@pytest.mark.parametrize('release', [False, True])
def test_busy_actor_must_finish_its_own_retirement_before_prefetch(short_path, release):
    events = []
    gate = DecodePhaseGate(short_path, 'decode', (832, 1472, 49), lambda: events.append('submitted'),
        retirement=lambda: release, on_retired=lambda decision, receipt: events.append(('retired', decision)))
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(str(gate.path))
        client.sendall((json.dumps({k: gate.pin[k] for k in ('schema', 'token', 'stage', 'geometry')}) + '\n').encode())
        assert gate.poll() is False and not events
        decision = json.loads(client.recv(1024))
        assert decision == dict(schema=gate.schema, token=gate.token, retire_primary=release)
        client.sendall((json.dumps(dict(schema=gate.schema, token=gate.token, retirement_complete=True,
            retire_primary=release, receipt=dict(retired=release))) + '\n').encode())
        assert gate.poll() and events == [('retired', release), 'submitted']
        assert json.loads(client.recv(1024))['continued'] is True
    finally:
        client.close()
        gate.close()


def test_forged_retirement_cannot_release_the_decoder(short_path):
    calls = []
    gate = DecodePhaseGate(short_path, 'decode', (832, 1472, 49), lambda: calls.append('submitted'),
        retirement=lambda: True, on_retired=lambda *_: calls.append('retired'))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        try:
            client.connect(str(gate.path))
            client.sendall((json.dumps({k: gate.pin[k] for k in ('schema', 'token', 'stage', 'geometry')}) + '\n').encode())
            assert not gate.poll()
            client.recv(1024)
            client.sendall((json.dumps(dict(schema=gate.schema, token=gate.token, retirement_complete=True,
                retire_primary=True, receipt=dict(retired=False))) + '\n').encode())
            with pytest.raises(RuntimeError, match='retirement differs'):
                gate.poll()
            assert not calls
        finally:
            gate.close()


@pytest.mark.parametrize('capacity,started,primary_deferred,aux_deferred', [
    (40,False,False,False),(51,True,False,True),(80,True,True,False),(110,True,False,False)])
def test_component_prefetch_honors_encoder_priority_and_available_capacity(tmp_path,monkeypatch,capacity,started,primary_deferred,aux_deferred):
    import core_infra.runtime.native_weights as native_weights
    actions, commands = [], [];state={'auxiliary_needed':52}
    def prefetch_auxiliary():
        actions.append('prefetch-aux');state['auxiliary_needed']=0
        return {'transferred_bytes':52}
    class Client:
        def __init__(self, socket_path, command, path):
            request = json.loads(command[-1])
            commands.append(request)
            path.write_text(json.dumps(dict(ok=True, details=dict(owner_pid=123, device_uuid='GPU-0',
                request_id=request['request_id'], recipe_sha256='a'*64, generation=1, payload_verified=True,
                copy_complete=True, gpu_prepare_complete=True, host_pinned_bytes=0))))
        def poll(self):return 0
        def close(self):pass
    monkeypatch.setattr(native_weights, 'NativeControlClient', Client)
    owner = SimpleNamespace(identity=dict(owner_pid=123, device_uuid='GPU-0'), directory=tmp_path,
        socket_paths={'dit': tmp_path/'unused'}, verify_identity=lambda _: None,observe=lambda:None)
    backend = NativeWeightBackend.standard(owner, 'target', requirements=WeightRequirements(51, auxiliary_device_bytes=52),
        payload=lambda _: {}, auxiliary_device_reservation=lambda:state['auxiliary_needed'],
        on_activate=lambda _: actions.append('activate'),prefetch_auxiliary=prefetch_auxiliary)
    ticket = Ticket('next', ModelKey('target', 'revision', 'a'*64))
    # Pure admission decisions need no fabricated native completion. Actual
    # partial and full inventories are exercised in test_composite_preload.
    plan=backend.plan_for_capacity(ticket,capacity)
    assert (plan.device_bytes<=capacity) is started
    assert plan.deferred_primary is primary_deferred and plan.deferred_auxiliary is aux_deferred
    assert not commands and not actions


def test_auxiliary_only_cancellation_keeps_its_lease_until_native_restore_completes(tmp_path,monkeypatch):
    import threading,time
    from test_composite_preload import fixture
    finish=threading.Event();reserved={'bytes':16}
    backend,_,ticket,_,_=fixture(tmp_path,monkeypatch,gate=finish,reserved=reserved)
    broker=WeightPrefetchBroker(123,'GPU-0');broker.register(ticket.model.family,backend);broker.enqueue(ticket)
    assert broker.open_decode_window(DecodeWindow('source',123,'GPU-0',True,20,0,0,200))
    handle=broker.pending.handle;broker.cancel(ticket.request_id)
    assert broker.pending is not None and broker.poll() is None and reserved['bytes']==16
    finish.set()
    while broker.pending is not None:broker.poll();time.sleep(.001)
    assert handle.reaped and not backend._resident_components and not broker.failed


def declared_plan():
    policy=(24,32<<20,4,1664<<20)
    return NativePreloadPlan(tuple(NativePreloadComponent(name,i,1,size,str(i+1)*64,policy,(role,))
        for i,(name,size,role) in enumerate([('encoder',20,'encoder'),('dit',60,'dit'),('decoder',20,'decoder')])))


def declared_receipt(operation='warm',**fields):
    plan=declared_plan();rows=[]
    for c in plan.components:
        row=dict(name=c.name,priority=c.priority,tensor_count=c.tensor_count,payload_bytes=c.payload_bytes,
            manifest_sha256=c.manifest_sha256,reader_policy=dict(zip(('workers','chunk_bytes','pinned_slots','budget_bytes'),c.reader_policy)),
            host_ready=True,device_uuid='GPU-0',verified_tensor_count=c.tensor_count,verified_payload_bytes=c.payload_bytes)
        if operation=='prefetch':row.update(resident_tensor_count=1,resident_payload_bytes=c.payload_bytes,
            uploaded_tensor_count=1,uploaded_payload_bytes=c.payload_bytes,reused_tensor_count=0,reused_payload_bytes=0,copy_complete=True)
        rows.append(row)
    return dict(host_pinned_bytes=100,host_weights_ready=True,
        reader_policy=rows[0]['reader_policy'].copy(),device_bytes_uploaded=100 if operation=='prefetch' else 0,
        preload_inventory=dict(schema='native-preload-inventory-v1',components=rows,
            dispatch_order=['encoder','dit','decoder'] if operation=='prefetch' else []),**fields)


def declared_backend(owner):
    return NativeWeightBackend.standard(owner,'declared',requirements=WeightRequirements(100,pinned_host_bytes=200),
        payload=lambda _: {},protocol=NativeModelProtocol('admitted-test-loader',1,('encoder','dit','decoder'),frozenset({'decode'}),
            ('host_weights_ready',),True),preload_plan=lambda _:declared_plan())


@pytest.mark.parametrize('broken',['custom','missing-protocol','replaced-copy','overridden-start','topology','phase'])
def test_serving_registration_rejects_nonconforming_model_paths(broken):
    from core_infra.runtime.resident_service import ResidentModelService
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-0'))
    adapter=SimpleNamespace(windows={'decode':DecodeWindowPolicy(0)},startup=lambda:[])
    backend=declared_backend(owner)
    if broken=='custom':backend=SimpleNamespace(family='declared')
    if broken=='missing-protocol':backend.protocol=None
    if broken=='replaced-copy':backend._copy=lambda *_:None
    if broken=='overridden-start':backend.start=lambda *_:None
    if broken=='topology':owner.identity['devices']=[dict(device_uuid='GPU-0'),dict(device_uuid='GPU-1')]
    if broken=='phase':adapter.windows['invented']=DecodeWindowPolicy(0)
    service=ResidentModelService.__new__(ResidentModelService);broker=WeightPrefetchBroker(123,'GPU-0')
    with pytest.raises((TypeError,ValueError)):service.register_backend(broker,adapter,backend)
    assert not broker.backends


def test_serving_registration_admits_only_the_declared_standard_route():
    from core_infra.runtime.resident_service import ResidentModelService
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-0'))
    adapter=SimpleNamespace(windows={'decode':DecodeWindowPolicy(0)},startup=lambda:[])
    backend=declared_backend(owner);broker=WeightPrefetchBroker(123,'GPU-0')
    service=ResidentModelService.__new__(ResidentModelService);service.backend_families={}
    service.register_backend(broker,adapter,backend)
    assert broker.backends['declared'] is backend


@pytest.mark.parametrize('changed',['missing','workers','chunk_bytes','pinned_slots','budget_bytes','rank'])
def test_actual_preload_must_keep_the_cold_reader_policy(changed):
    backend=declared_backend(SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-0')))
    policy=dict(workers=24,chunk_bytes=32<<20,pinned_slots=4,budget_bytes=1664<<20)
    first=declared_receipt()
    backend.observe_receipt(first,operation='warm',expected_plan=declared_plan())
    second=declared_receipt('prefetch')
    if changed=='missing':second.pop('reader_policy')
    elif changed=='rank':second['devices']=[dict(reader_policy={**policy,'workers':1})]
    else:second['reader_policy'][changed]+=1
    with pytest.raises(RuntimeError,match='reader policy'):backend.observe_receipt(second,operation='prefetch',expected_plan=declared_plan())


@pytest.mark.parametrize('bad',['none','wrong-ticket','wrong-recipe','incomplete','no-protocol'])
def test_model_dispatch_cannot_bypass_the_framework_weight_barrier(bad):
    from core_infra.runtime.resident_service import ResidentModelService
    service=ResidentModelService.__new__(ResidentModelService);events=[]
    ticket=Ticket('current',ModelKey('declared','revision','a'*64))
    receipt=dict(request_id=ticket.request_id,recipe_sha256='a'*64,copy_complete=True,payload_verified=True,
        gpu_prepare_complete=True,framework_protocol=dict(schema='resident-native-v1',family='declared'))
    if bad=='none':receipt=None
    if bad=='wrong-ticket':receipt['request_id']='previous'
    if bad=='wrong-recipe':receipt['recipe_sha256']='b'*64
    if bad=='incomplete':receipt['copy_complete']=False
    if bad=='no-protocol':receipt.pop('framework_protocol')
    service.prepare_transition=lambda *_:events.append('transition')
    service.prepare_weights=lambda *_:events.append('weights') or receipt
    with pytest.raises(RuntimeError,match='framework-prepared receipt'):
        service.prepare_dispatch(dict(ticket=ticket),lambda:None,{'status':'foreground'})
    assert events==['transition','weights']


@pytest.mark.parametrize('mode',['ordinary','wrong-family','bad-warm'])
def test_framework_prepares_before_dispatch_even_when_model_has_no_prepare_call(tmp_path,monkeypatch,mode):
    import asyncio
    import threading
    import time
    import core_infra.runtime.native_weights as native_weights
    from core_infra.runtime.resident_service import Admitted,ResidentModelService
    events=[];policy=dict(workers=24,chunk_bytes=32<<20,pinned_slots=4,budget_bytes=1664<<20)
    class Owner:
        identity=dict(owner_pid=123,owner_instance='stable',device_uuid='GPU-0')
        directory=tmp_path;socket_paths={'dit':tmp_path/'unused'}
        def observe(self):pass
        def attach(self,router):pass
        def verify_identity(self,value):assert value['owner_pid']==123
        def establish_identity(self,*args):
            return dict(self.identity,device_free_bytes=1000,primary_reclaimable_bytes=0,transaction_idle=True)
        def rpc(self,command,*args):
            assert json.loads(command[-1])['op']=='warm';events.append('warm')
            value=declared_receipt(**self.identity);value['host_weights_ready']=mode!='bad-warm';return value
        def retire(self):events.append('retire')
    class Client:
        def __init__(self,socket,command,path):
            request=json.loads(command[-1]);assert request['op']=='prefetch';events.append('prefetch')
            path.write_text(json.dumps(dict(ok=True,details=declared_receipt('prefetch',**Owner.identity,request_id=request['request_id'],
                recipe_sha256='a'*64,generation=1,payload_verified=True,copy_complete=True,gpu_prepare_complete=True,
                ))))
        def poll(self):return 0
        def close(self):pass
    class Model:
        workflows=('declared',);counts_separately=True;windows={'decode':DecodeWindowPolicy(0)}
        def weights(self,owner,router):return declared_backend(owner)
        def startup(self):return [Admitted({'workflow':'declared'},ModelKey('declared','revision','a'*64))]
        def admit(self,request,checkpoint):
            return (Admitted(request,ModelKey('unregistered','revision','a'*64)) if mode=='wrong-family' else self.startup()[0])
        def dispose(self,admitted):pass
        async def generate(self,item,router,checkpoint,cancellation,handoff):
            assert events==['warm','prefetch']
            assert handoff['receipt']['framework_protocol']['schema']=='resident-native-v1'
            with pytest.raises(ValueError,match='undeclared source window'):router.window('undeclared')
            assert router.prepare_weights(item,checkpoint,handoff) is handoff['receipt']
            assert events==['warm','prefetch'],'same handoff must not submit duplicate loads'
            events.append('inference')
            return dict(timing=dict(first_dit_start=dict(Owner.identity,clock='CLOCK_MONOTONIC',monotonic_ns=time.monotonic_ns())))
    base=SimpleNamespace(closed=threading.Event(),request_timeout=30,broken=False)
    monkeypatch.setattr(native_weights,'NativeControlClient',Client)
    service=ResidentModelService(base,[Model()],owner_factory=lambda *_:Owner(),host_budget_bytes=1000)
    if mode=='wrong-family':
        with pytest.raises(ValueError,match='registered backend'):asyncio.run(service.generate_async({'workflow':'declared'}))
        assert events==['retire'];return
    if mode=='bad-warm':
        with pytest.raises(RuntimeError,match='declared loader path'):asyncio.run(service.preload_models())
        assert events==['warm','retire'] and service.failed and not service.host_preload_ready;return
    result=asyncio.run(service.generate_async({'workflow':'declared'}))
    assert events==['warm','prefetch','inference']
    assert result['timing']['weight_handoff']['receipt']['copy_complete']


def test_failed_registration_retires_the_unpublished_native_owner():
    import threading
    from core_infra.runtime.resident_service import ResidentModelService
    events=[]
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-0'),establish_identity=lambda *_:None,
        retire=lambda:events.append('retired'))
    model=SimpleNamespace(workflows=('invalid',),windows={},weights=lambda *_:SimpleNamespace(family='invalid'))
    service=ResidentModelService(SimpleNamespace(closed=threading.Event()),[model],owner_factory=lambda *_:owner,host_budget_bytes=1000)
    with pytest.raises(TypeError,match='NativeWeightBackend.standard'):service.bootstrap(lambda:None)
    assert events==['retired'] and service.native_owner is None


@pytest.mark.parametrize('marker',[None,False,1])
def test_host_warm_cannot_claim_readiness_without_its_actual_loader_proof(marker):
    backend=declared_backend(SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-0')))
    value=declared_receipt();value.pop('host_weights_ready')
    if marker is not None:value['host_weights_ready']=marker
    with pytest.raises(RuntimeError,match='declared loader path'):backend.observe_receipt(value,operation='warm',expected_plan=declared_plan())
