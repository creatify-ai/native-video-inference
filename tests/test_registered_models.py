"""Registered models preserve one owner and submitted-copy ownership on cancellation."""
import asyncio
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
from core_infra.runtime.resident_service import Admitted,ResidentModelService as ServingResidentModelService,RequestRejected
from core_infra.runtime.weight_prefetch import CopyPlan,DecodeWindowPolicy,ModelKey,ReadyWeights,Ticket


class ResidentModelService(ServingResidentModelService):
    """Exercise queue/ownership mechanics with deterministic fake transports.

    The real serving registration and mandatory dispatch barrier are tested
    separately in test_switch_integration.py with standard native bindings.
    """
    def register_backend(self,broker,adapter,backend):
        broker.register(backend.family,backend);self.backend_families[id(adapter)]=backend.family
    def prepare_dispatch(self,item,checkpoint,handoff):self.prepare_transition(item,checkpoint,handoff)


class Base:
    world_size=1
    factory=object
    request_timeout=30
    on_resident_failure=None
    broken=False
    def __init__(self):self.closed=threading.Event()
    def health(self):return json.dumps(dict(status='ok',workflows=[],capabilities={},requests_served=0))
    async def aclose(self):self.closed.set()


class Owner:
    identity=dict(owner_pid=123,owner_instance='fixed-lifetime',device_uuid='GPU-one')
    retired=False
    def establish_identity(self,checkpoint=lambda:None):
        return dict(self.identity,device_free_bytes=1<<40,primary_reclaimable_bytes=0,transaction_idle=True)
    def observe(self):pass
    def attach(self,router):self.router=router
    def retire(self):self.retired=True




class Copy:
    def __init__(self,backend,ticket):self.backend,self.ticket=backend,ticket;self.abandoned=False;self.ready=None
    def poll(self):
        if not self.backend.complete:return None
        if self.ready is None:
            self.backend.generation+=1
            self.ready=ReadyWeights(self.ticket.model,123,'GPU-one',self.backend.generation,True,True,True)
        if self.abandoned:self.backend.discarded+=1
        return self.ready
    def abandon(self):self.abandoned=True
    def adopt(self,request_id,ready):
        assert not self.abandoned and request_id==self.ticket.request_id and ready==self.ready
        return dict(request_id=request_id,copy_complete=True)


class Backend:
    owner_pid,device_uuid,host_pinned_bytes=123,'GPU-one',0
    def __init__(self,family):self.family=family;self.complete=False;self.generation=self.discarded=0;self.copies=[]
    def plan(self,ticket):return CopyPlan(ticket.model,100,0)
    def start(self,ticket,plan,window):
        copy=Copy(self,ticket);self.copies.append(copy);return copy


def test_retained_cpu_ram_is_charged_once_before_and_after_registration():
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    backend=NativeWeightBackend.standard(Owner(),'h3',requirements=WeightRequirements(100,pinned_host_bytes=70),
        payload=lambda _: {})
    backend.observe_receipt({'host_pinned_bytes':20,'host_resident_bytes':60})
    assert backend.host_pinned_bytes==60  # This existing property is the broker's RAM reservation.
    backend.observe_receipt({'host_pinned_bytes':60,'host_resident_bytes':60})
    assert backend.host_pinned_bytes==60
    backend.observe_receipt({'host_pinned_bytes':50})  # Backward-compatible original receipt.
    assert backend.host_pinned_bytes==50
    for invalid in ({'host_pinned_bytes':20,'host_resident_bytes':71},
                    {'host_pinned_bytes':61,'host_resident_bytes':60},
                    {'host_pinned_bytes':True,'host_resident_bytes':60},
                    {'host_pinned_bytes':20,'host_resident_bytes':None}):
        with pytest.raises(RuntimeError,match='native host residency'):backend.observe_receipt(invalid)
    assert backend.host_pinned_bytes==50


def test_standard_plan_reserves_remaining_primary_ram_independently_of_context():
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    state={'warmed':False,'auxiliary_reads':0}
    def auxiliary():
        state['auxiliary_reads']+=1
        return 13
    backend=NativeWeightBackend.standard(Owner(),'h3',
        requirements=WeightRequirements(100,pinned_host_bytes=70,cold_headroom_bytes=50,
            warm_headroom_bytes=10,auxiliary_pinned_host_bytes=20),payload=lambda _: {},
        warmed=lambda:state['warmed'],auxiliary_host_residency=auxiliary)
    ticket=Ticket('bounded-host-growth',ModelKey('h3','fixed','a'*64))
    initial=backend.plan(ticket)
    assert (initial.device_bytes,initial.pinned_host_bytes)==(150,70)
    backend._initialized=True  # Context reuse alone cannot waive future host growth.
    assert (backend.plan(ticket).device_bytes,backend.plan(ticket).pinned_host_bytes)==(110,70)
    for receipt,remaining,held in (
            ({'host_pinned_bytes':0,'host_resident_bytes':20},50,20),
            ({'host_pinned_bytes':20,'host_resident_bytes':60},10,60),
            ({'host_pinned_bytes':70,'host_resident_bytes':70},0,70),
            ({'host_pinned_bytes':50},20,50)):
        backend.observe_receipt(receipt)
        plan=backend.plan(ticket)
        assert (plan.device_bytes,plan.pinned_host_bytes)==(110,remaining)
        assert backend.host_pinned_bytes==held+13
        assert held+plan.pinned_host_bytes==70
    assert state['auxiliary_reads']==4,'planning must not inspect or subtract a second auxiliary snapshot'
    state['warmed']=True
    assert backend.plan(ticket).pinned_host_bytes==0
    assert backend.host_pinned_bytes==83


@pytest.mark.parametrize('available,allowed',[(49,False),(50,True)])
def test_partial_host_receipt_cannot_admit_copy_without_remaining_capacity(available,allowed):
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    from core_infra.runtime.weight_prefetch import DecodeWindow,WeightPrefetchBroker
    backend=NativeWeightBackend.standard(Owner(),'h3',
        requirements=WeightRequirements(100,pinned_host_bytes=70),payload=lambda _: {})
    backend.observe_receipt({'host_pinned_bytes':0,'host_resident_bytes':20})
    submitted=[]
    backend.start=lambda ticket,plan,window:submitted.append(plan) or object()
    broker=WeightPrefetchBroker(123,'GPU-one');broker.register('h3',backend)
    broker.enqueue(Ticket('next',ModelKey('h3','fixed','a'*64)))
    window=DecodeWindow('active',123,'GPU-one',True,1000,0,0,available)
    assert broker.open_decode_window(window) is allowed
    assert bool(submitted) is allowed
    if allowed:assert submitted[0].pinned_host_bytes==50
    else:assert broker.events[-1]['reason']=='host_memory_reserved'


class Model:
    counts_separately=True
    windows={'tail':DecodeWindowPolicy(0)}
    def __init__(self,name,entered=None,release=None):
        self.workflows=(name,);self.name=name;self.backend=Backend(name)
        self.entered,self.release=entered,release;self.disposed=[]
        if name!='first':self.windows={}
    def admit(self,request,checkpoint):return Admitted(request,ModelKey(self.name,'revision','a'*64))
    def dispose(self,admitted):self.disposed.append(admitted.request['id'])
    def weights(self,owner,router):return self.backend
    async def generate(self,item,router,checkpoint,cancellation,handoff):
        if self.entered is not None:
            self.entered.set();router.window('tail');await self.release.wait()
        checkpoint();return {'workflow':self.name}


def test_cancelled_successor_cannot_free_dma_or_cancel_the_active_request():
    async def exercise():
        entered,release=asyncio.Event(),asyncio.Event();owner=Owner()
        first,second=Model('first',entered,release),Model('second')
        service=ResidentModelService(Base(),[first,second],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        active=asyncio.create_task(service.generate_async({'workflow':'first','id':'active'}))
        await entered.wait()
        next_request=asyncio.create_task(service.generate_async({'workflow':'second','id':'cancelled'}))
        while len(service.tickets)<2:await asyncio.sleep(0)
        assert service.poll()
        active_cancellation=service._cancellation
        next_request.cancel()
        with pytest.raises(asyncio.CancelledError):await next_request
        assert service._cancellation is active_cancellation and not active_cancellation.is_set()
        assert service.broker.pending.abandoned and second.backend.discarded==0
        assert not owner.retired and second.disposed==['cancelled']
        second.backend.complete=True
        assert service.broker.poll() is None
        assert service.broker.pending is None and second.backend.discarded==1
        release.set();await active
        assert not service.broken and first.disposed==['active']
        await service.generate_async({'workflow':'second','id':'after-cancel'})
        assert json.loads(service.health())['requests_served']==2
        await service.aclose()
    asyncio.run(exercise())


@pytest.mark.parametrize('blocked', [None, 'active-transaction', 'submitted-copy'])
@pytest.mark.parametrize('request_selected',[False,True])
def test_foreground_capacity_is_measured_after_idle_layout_and_workspace_release(blocked,request_selected):
    events=[];capacity={'free':20}
    class IdleOwner(Owner):
        def establish_identity(self,checkpoint=lambda:None):
            events.append('memory')
            return dict(self.identity,device_free_bytes=capacity['free'],primary_reclaimable_bytes=0,
                        transaction_idle=blocked!='active-transaction')
        def release_idle_workspaces(self,checkpoint):events.append('workspace');capacity['free']+=50
    class Target(Backend):
        requires_idle_workspace_release=True
        def preload(self,*args,force_revalidate=False):
            assert force_revalidate is False
            events.append('warm')
            return {}
        def start(self,ticket,plan,window):
            events.append('copy');assert window.free_device_bytes==110
            self.complete=True
            return super().start(ticket,plan,window)
    def evict():events.append('evict');capacity['free']+=40
    owner=IdleOwner();target=Target('target')
    options={'warm_on_foreground':False} if request_selected else {}
    service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=1000,**options)
    service.native_owner=owner
    service.broker=SimpleNamespace(backends={'source':SimpleNamespace(discard=evict),'target':target},
                                  pending=object() if blocked=='submitted-copy' else None)
    ticket=Ticket('foreground',ModelKey('target','revision','a'*64))
    if blocked:
        with pytest.raises(RuntimeError):service.prepare_weights({'ticket':ticket},lambda:None,{'status':'foreground'})
        assert events==([] if request_selected else ['warm'])+['memory']
    else:
        receipt=service.prepare_weights({'ticket':ticket},lambda:None,{'status':'foreground'})
        assert receipt['copy_complete']
        assert events==([] if request_selected else ['warm'])+['memory','evict','workspace','memory','copy']


@pytest.mark.parametrize('required,accepted',[(55,True),(80,False)])
def test_foreground_credits_reusable_target_cache_without_double_counting_primary(required,accepted):
    class CachedOwner(Owner):
        def establish_identity(self,checkpoint=lambda:None):
            return dict(self.identity,device_free_bytes=20,primary_reclaimable_bytes=30,transaction_idle=True)
    class CachedTarget(Backend):
        def preload(self,*args,force_revalidate=False):return {}
        def resident_device_bytes(self):return 40
        def plan(self,ticket):return CopyPlan(ticket.model,required,0)
        def start(self,ticket,plan,window):
            assert window.copy_capacity==60
            self.complete=True
            return super().start(ticket,plan,window)
    owner=CachedOwner();target=CachedTarget('target')
    service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=1000)
    service.native_owner=owner;service.broker=SimpleNamespace(backends={'target':target},pending=None)
    item={'ticket':Ticket('repeat',ModelKey('target','revision','a'*64))}
    if accepted:assert service.prepare_weights(item,lambda:None,{'status':'foreground'})['copy_complete']
    else:
        with pytest.raises(RuntimeError,match='idle device capacity'):
            service.prepare_weights(item,lambda:None,{'status':'foreground'})


@pytest.mark.parametrize('used,accepted',[(180,True),(181,False),(-1,False)])
def test_standard_reusable_residency_has_an_explicit_weight_plus_cache_bound(used,accepted):
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-one'))
    backend=NativeWeightBackend.standard(owner,'new-model',
        requirements=WeightRequirements(100,cached_device_bytes=80),payload=lambda _: {},
        resident_device_residency=lambda:used)
    if accepted:assert backend.resident_device_bytes()==used
    else:
        with pytest.raises(RuntimeError,match='resident device payload'):backend.resident_device_bytes()


def test_reusable_cache_bound_cannot_be_an_implicit_boolean():
    from core_infra.runtime.native_weights import WeightRequirements
    with pytest.raises(ValueError,match='byte bounds'):WeightRequirements(100,cached_device_bytes=True)


def dual_memory_backend():
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    devices=[dict(device_uuid='GPU-0'),dict(device_uuid='GPU-1')]
    memory=dict(owner_pid=123,device_uuid='GPU-0',transaction_idle=True,device_free_bytes=20,
        primary_reclaimable_bytes=0,devices=[dict(device_uuid='GPU-0',device_free_bytes=20,
            primary_reclaimable_bytes=70,device_total_bytes=200),
            dict(device_uuid='GPU-1',device_free_bytes=60,primary_reclaimable_bytes=50,device_total_bytes=200)])
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-0',devices=devices),
        establish_identity=lambda *_:memory)
    resident={'GPU-0':80,'GPU-1':40}
    backend=NativeWeightBackend.standard(owner,'third-model',requirements=WeightRequirements(100,execution_device_bytes=90),
        payload=lambda _: {},resident_device_residency=lambda:resident)
    return owner,backend,memory,resident


def test_dual_execution_correlates_free_and_reusable_bytes_on_each_gpu():
    owner,backend,memory,_=dual_memory_backend()
    assert backend.resident_device_bytes()==40
    service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=1000)
    service.native_owner=owner;service.broker=SimpleNamespace(backends={'third-model':backend},pending=None)
    handoff={'status':'ready'}
    service.prepare_transition({'ticket':Ticket('repeat',ModelKey('third-model','revision','a'*64))},lambda:None,handoff)
    assert handoff['execution_memory']['capacity_bytes']==100
    assert [row['capacity_bytes'] for row in handoff['execution_memory']['devices']]==[100,100]
    # min(free) + min(reusable) would incorrectly reject this request at 60.
    assert memory['device_free_bytes']+backend.resident_device_bytes()<90


def test_dual_copy_capacity_uses_per_gpu_union_without_double_counting():
    owner,standard,memory,_=dual_memory_backend()
    class Target(Backend):
        def preload(self,*_,force_revalidate=False):return {}
        device_memory_budget=standard.device_memory_budget
        def start(self,ticket,plan,window):
            assert window.copy_capacity==100
            self.complete=True
            return super().start(ticket,plan,window)
    target=Target('third-model')
    service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=1000)
    service.native_owner=owner;service.broker=SimpleNamespace(backends={'third-model':target},pending=None)
    receipt=service.prepare_weights({'ticket':Ticket('copy',ModelKey('third-model','revision','a'*64))},lambda:None,{'status':'foreground'})
    assert receipt['copy_complete']
    budget=standard.device_memory_budget(memory,include_primary=True)
    assert [row['capacity_bytes'] for row in budget['devices']]==[100,110]


@pytest.mark.parametrize('invalid',['missing','foreign','bool','overbound','duplicate-snapshot','overphysical'])
def test_per_gpu_reusable_receipts_reject_wrong_topology_and_impossible_bytes(invalid):
    _,backend,memory,resident=dual_memory_backend()
    if invalid=='missing':resident.pop('GPU-1')
    if invalid=='foreign':resident['GPU-foreign']=resident.pop('GPU-1')
    if invalid=='bool':resident['GPU-1']=True
    if invalid=='overbound':resident['GPU-1']=101
    if invalid=='duplicate-snapshot':memory['devices'][1]['device_uuid']='GPU-0'
    if invalid=='overphysical':memory['devices'][0]['device_total_bytes']=99
    with pytest.raises(RuntimeError):backend.device_memory_budget(memory)


def test_native_retirement_failure_does_not_mask_the_inference_error():
    class BrokenOwner(Owner):
        def retire(self):raise RuntimeError('cleanup failed')
    class FailedModel(Model):
        async def generate(self,*args):raise ValueError('actual inference failure')
    service=ResidentModelService(Base(),[FailedModel('failed')],owner_factory=lambda *_:BrokenOwner(),host_budget_bytes=1000)
    with pytest.raises(ValueError,match='actual inference failure'):
        asyncio.run(service.generate_async({'workflow':'failed','id':'root-error'}))
    assert service.failed


def test_proven_cpu_rejection_keeps_the_owner_available_for_the_next_request():
    class InputModel(Model):
        async def generate(self,item,*args):
            if item['admitted'].request['id']=='empty':raise RequestRejected('empty source audio')
            return {'workflow':self.name}
    async def exercise():
        owner=Owner();service=ResidentModelService(Base(),[InputModel('ltx25')],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        with pytest.raises(ValueError,match='empty source audio') as rejected:
            await service.generate_async({'workflow':'ltx25','id':'empty'})
        assert type(rejected.value) is ValueError
        assert not service.broken and not owner.retired and service.active is None and not service.tickets
        await service.generate_async({'workflow':'ltx25','id':'valid'})
        assert not owner.retired
        await service.aclose()
    asyncio.run(exercise())


def test_prefetched_ready_handoff_still_releases_previous_decoder_scratch():
    async def exercise():
        entered,release=asyncio.Event(),asyncio.Event();events=[]
        class IdleOwner(Owner):
            def release_idle_workspaces(self,checkpoint):events.append('released');return {'weights_preserved':True}
        class ReadyModel(Model):
            async def generate(self,item,router,checkpoint,cancellation,handoff):
                assert handoff['status']=='ready' and handoff['idle_workspaces_released'] is True
                assert handoff['idle_workspace_release']['weights_preserved'] is True and events==['released']
                return {'workflow':self.name}
        owner=IdleOwner();first=Model('first',entered,release);second=ReadyModel('second')
        second.backend.requires_idle_workspace_release=True;second.backend.complete=True
        service=ResidentModelService(Base(),[first,second],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        active=asyncio.create_task(service.generate_async({'workflow':'first','id':'active'}))
        await entered.wait()
        next_request=asyncio.create_task(service.generate_async({'workflow':'second','id':'next'}))
        while len(service.tickets)<2:await asyncio.sleep(0)
        assert service.poll()
        service.broker.poll();release.set();await active;await next_request
        assert not owner.retired and not service.broken
        await service.aclose()
    asyncio.run(exercise())


def test_ready_handoff_releases_foreign_weights_before_restoring_auxiliary_weights_once():
    events=[]
    class IdleOwner(Owner):
        def release_idle_workspaces(self,checkpoint):events.append('scratch')
    target=SimpleNamespace(requires_idle_workspace_release=True,host_pinned_bytes=20,
        activate=lambda checkpoint:events.append('restore') or {'model_files_reread':False})
    source=SimpleNamespace(host_pinned_bytes=30,retained_host_allocation_bytes=40,
        discard=lambda:events.append('evict') or {'weights_released':True})
    owner=IdleOwner();service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=100)
    service.native_owner=owner;service.broker=SimpleNamespace(backends={'source':source,'target':target},pending=None)
    ticket=Ticket('next',ModelKey('target','revision','a'*64));handoff={'status':'ready'}
    service.prepare_transition({'ticket':ticket},lambda:None,handoff)
    service.prepare_transition({'ticket':ticket},lambda:None,handoff)
    assert events==['evict','scratch','restore'] and handoff['weight_activation']['model_files_reread'] is False
    service.host_budget_bytes=89
    with pytest.raises(RuntimeError,match='host budget'):service.discard_backend(source)
    assert events==['evict','scratch','restore']


@pytest.mark.parametrize('geometry,idle,expected',[(None,True,False),((8,8,9),False,False),((8,8,9),True,True)])
def test_source_weights_are_reclaimed_only_in_a_calibrated_idle_cross_model_window(geometry,idle,expected):
    capacity={'free':20};events=[]
    class IdleOwner(Owner):
        def establish_identity(self,checkpoint=lambda:None):
            return dict(self.identity,device_free_bytes=capacity['free'],primary_reclaimable_bytes=0,transaction_idle=idle)
    source,target=Model('first'),Model('second')
    source.windows={'tail':DecodeWindowPolicy(20,geometries=frozenset({(8,8,9)}))}
    source.backend.reclaim_during_decode=True
    def discard():events.append('release');capacity['free']=200
    source.backend.discard=discard
    service=ResidentModelService(Base(),[source,target],owner_factory=lambda *_:IdleOwner(),host_budget_bytes=1000)
    service.bootstrap(lambda:None)
    first={'ticket':Ticket('active',ModelKey('first','revision','a'*64)),'alive':True,'adapter':source}
    second={'ticket':Ticket('next',ModelKey('second','revision','a'*64)),'admitted':None,'adapter':target,'alive':True}
    service.active=first;service.tickets={'active':first,'next':second}
    assert service.window('tail',geometry=geometry) is expected
    assert events==(['release'] if expected else [])
    if expected:
        service.poll();assert events==['release'] and len(target.backend.copies)==1


def test_native_auxiliary_host_accounting_adds_the_snapshot_and_rejects_overruns():
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    used={'bytes':0}
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-one'))
    backend=NativeWeightBackend.standard(owner,'h3',requirements=WeightRequirements(100,pinned_host_bytes=70,
        auxiliary_pinned_host_bytes=50),payload=lambda _: {},auxiliary_host_residency=lambda:used['bytes'])
    backend.observe_receipt({'host_pinned_bytes':60})
    used['bytes']=40
    assert backend.host_pinned_bytes==100 and backend.retained_host_allocation_bytes==10
    used['bytes']=51
    with pytest.raises(RuntimeError,match='auxiliary host residency'):_=backend.host_pinned_bytes




def test_standard_primary_eviction_retains_auxiliaries_until_memory_pressure():
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    events=[]
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-one'),
        rpc=lambda *args:events.append('primary') or {},verify_identity=lambda _:None)
    backend=NativeWeightBackend.standard(owner,'third-model',requirements=WeightRequirements(100),payload=lambda _: {},
        on_primary_evict=lambda:events.append('bookkeeping'),on_evict=lambda:events.append('auxiliary'))
    backend.discard_primary()
    assert events==['primary','bookkeeping']
    backend.release_auxiliary()
    assert events==['primary','bookkeeping','auxiliary']
    backend.discard()
    assert events[-3:]==['primary','bookkeeping','auxiliary']


@pytest.mark.parametrize('free,immediate',[(20,True),(19,False)])
def test_speculative_reserve_waits_for_decoder_drain_without_evicting_auxiliaries(free,immediate):
    capacity={'free':free};events=[]
    class IdleOwner(Owner):
        def establish_identity(self,checkpoint=lambda:None):
            return dict(self.identity,device_free_bytes=capacity['free'],primary_reclaimable_bytes=0,transaction_idle=True)
    source,target=Model('first'),Model('second')
    source.windows={'tail':DecodeWindowPolicy(20,geometries=frozenset({(8,8,9)}))}
    source.backend.reclaim_during_decode=True
    def primary():events.append('primary');capacity['free']+=100
    source.backend.discard_primary=primary
    source.backend.release_auxiliary=lambda:pytest.fail('speculative copy cannot force auxiliary restoration')
    source.backend.discard=lambda:pytest.fail('full eviction discards reusable auxiliary weights')
    service=ResidentModelService(Base(),[source,target],owner_factory=lambda *_:IdleOwner(),host_budget_bytes=1000)
    service.bootstrap(lambda:None)
    first={'ticket':Ticket('active',ModelKey('first','revision','a'*64)),'alive':True,'adapter':source}
    second={'ticket':Ticket('next',ModelKey('second','revision','a'*64)),'admitted':None,'adapter':target,'alive':True}
    service.active=first;service.tickets={'active':first,'next':second}
    assert service.window('tail',geometry=(8,8,9)) is immediate
    if not immediate:
        assert not target.backend.copies
        assert service.broker.events[0]['event']=='waiting_for_copy_capacity'
        assert not any(row['event']=='started' for row in service.broker.events)
        # The same admitted successor is copied as soon as source scratch
        # drains, with its pinned auxiliaries preserved throughout.
        capacity['free']+=1
        assert service.poll() is True
    service.poll()
    assert events==['primary']
    assert len(target.backend.copies)==1


@pytest.mark.parametrize('free,release_aux',[(30,False),(20,True)])
def test_execution_reservation_releases_prior_scratch_before_auxiliary_pressure(free,release_aux):
    capacity={'free':free};events=[]
    class IdleOwner(Owner):
        def establish_identity(self,checkpoint=lambda:None):
            return dict(self.identity,device_free_bytes=capacity['free'],primary_reclaimable_bytes=0,transaction_idle=True)
        def release_idle_workspaces(self,checkpoint):events.append('scratch');capacity['free']+=20
    def auxiliary():events.append('auxiliary');capacity['free']+=40
    target=SimpleNamespace(requires_idle_workspace_release=True,host_pinned_bytes=0,
        execution_reservation=lambda ticket:80,resident_device_bytes=lambda:30,
        activate=lambda checkpoint:events.append('activate'))
    source=SimpleNamespace(host_pinned_bytes=0,discard_primary=lambda:events.append('primary'),release_auxiliary=auxiliary)
    owner=IdleOwner();service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=100)
    service.native_owner=owner;service.broker=SimpleNamespace(backends={'source':source,'target':target},pending=None)
    ticket=Ticket('next',ModelKey('target','revision','a'*64));handoff={'status':'ready'}
    service.prepare_transition({'ticket':ticket},lambda:None,handoff)
    assert events==['primary','scratch']+(['auxiliary'] if release_aux else [])+['activate']
    assert handoff['execution_memory']['required_bytes']==80
    assert handoff['execution_memory']['resident_payload_bytes']==30


def test_execution_cannot_start_when_auxiliary_release_does_not_make_it_fit():
    target=SimpleNamespace(host_pinned_bytes=0,execution_reservation=lambda ticket:1<<41,
        resident_device_bytes=lambda:0,activate=lambda checkpoint:pytest.fail('execution must stay closed'))
    source=SimpleNamespace(host_pinned_bytes=0,discard_primary=lambda:None,release_auxiliary=lambda:None)
    owner=Owner();service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=100)
    service.native_owner=owner;service.broker=SimpleNamespace(backends={'source':source,'target':target},pending=None)
    with pytest.raises(RuntimeError,match='execution exceeds'):
        service.prepare_transition({'ticket':Ticket('next',ModelKey('target','revision','a'*64))},lambda:None,{'status':'ready'})














def test_execution_and_resident_payload_receipts_cannot_exceed_declared_bounds():
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    value={'execution':80,'resident':50}
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-one'))
    backend=NativeWeightBackend.standard(owner,'third',requirements=WeightRequirements(50,execution_device_bytes=80),
        payload=lambda _: {},execution_reservation=lambda _:value['execution'],resident_device_residency=lambda:value['resident'])
    ticket=Ticket('next',ModelKey('third','revision','a'*64))
    assert backend.execution_reservation(ticket)==80 and backend.resident_device_bytes()==50
    value['execution']=81
    with pytest.raises(RuntimeError,match='execution device reservation'):backend.execution_reservation(ticket)
    value['resident']=True
    with pytest.raises(RuntimeError,match='resident device payload'):backend.resident_device_bytes()


@pytest.mark.parametrize('capacity,expected',[(1000,150),(120,120)])
def test_native_copy_budget_cannot_exceed_its_declared_preparation_reservation(capacity,expected):
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-one'))
    backend=NativeWeightBackend.standard(owner,'third-model',
        requirements=WeightRequirements(100,cold_headroom_bytes=50,gpu_prepare_required=True),payload=lambda _: {})
    ticket=Ticket('bounded-copy',ModelKey('third-model','revision','a'*64))
    spec=backend._copy(ticket,SimpleNamespace(copy_capacity=capacity))
    assert json.loads(spec.command[2])['device_budget_bytes']==expected


def test_prefetch_reserves_the_auxiliary_device_destinations_before_submission():
    from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
    extra={'bytes':40}
    owner=SimpleNamespace(identity=dict(owner_pid=123,device_uuid='GPU-one'))
    backend=NativeWeightBackend.standard(owner,'h3',requirements=WeightRequirements(100,
        auxiliary_device_bytes=50),payload=lambda _: {},auxiliary_device_reservation=lambda:extra['bytes'])
    ticket=Ticket('reserved',ModelKey('h3','revision','a'*64))
    assert backend.plan(ticket).device_bytes==140
    extra['bytes']=0
    assert backend.plan(ticket).device_bytes==100
    for value in (51,-1,True):
        extra['bytes']=value
        with pytest.raises(RuntimeError,match='auxiliary device reservation'):backend.plan(ticket)


@pytest.mark.parametrize('cancel',[False,True])
def test_primary_copy_cannot_be_adopted_or_evicted_before_auxiliary_dma_finishes(monkeypatch,tmp_path,cancel):
    import core_infra.runtime.native_weights as native_weights
    entered=threading.Event();released=threading.Event();discarded=[]
    def auxiliary():
        entered.set();assert released.wait(5)
        return {'copy_complete':True,'model_files_reread':False}
    class Client:
        def __init__(self,socket,command,path):self.path=path
        def poll(self):
            self.path.write_text(json.dumps(dict(ok=True,details=dict(request_id='paired',owner_pid=123,
                device_uuid='GPU-one',generation=1,payload_verified=True,copy_complete=True,gpu_prepare_complete=True))))
            return 0
        def close(self):pass
    monkeypatch.setattr(native_weights,'NativeControlClient',Client)
    backend=SimpleNamespace(owner=SimpleNamespace(directory=tmp_path,socket_paths={'dit':tmp_path/'dit.sock'},
        verify_identity=lambda _:None),declared_preload=lambda _:None,
        prefetch_auxiliary=auxiliary,observe_receipt=lambda _,**kwargs:None,
        discard=lambda:discarded.append('evicted'))
    ticket=Ticket('paired',ModelKey('h3','revision','a'*64))
    handle=native_weights.NativeWeightCopy(backend,ticket,native_weights.NativeCopySpec(('prefetch',)))
    try:
        assert entered.wait(5) and handle.poll() is None and handle.ready is None
        with pytest.raises(RuntimeError,match='adoption ticket'):handle.adopt('paired',None)
        assert not handle.path.exists()  # Primary completed, auxiliary still owns its native DMA.
        if cancel:handle.abandon()
        assert handle.poll() is None and not discarded
        released.set();handle.auxiliary.result(timeout=5)
        ready=handle.poll()
        assert ready.copy_complete and discarded==(['evicted'] if cancel else [])
        if cancel:
            with pytest.raises(RuntimeError,match='adoption ticket'):handle.adopt('paired',ready)
        else:assert handle.adopt('paired',ready)['auxiliary_weights']['copy_complete'] is True
    finally:
        released.set()
        if handle.auxiliary_pool is not None:handle.auxiliary_pool.shutdown(wait=True)


@pytest.mark.parametrize('transport_failure',[False,True])
def test_failed_primary_receipt_still_drains_the_submitted_auxiliary_copy(monkeypatch,tmp_path,transport_failure):
    import core_infra.runtime.native_weights as native_weights
    entered=threading.Event();released=threading.Event()
    def auxiliary():
        entered.set();assert released.wait(5)
    class Client:
        def __init__(self,socket,command,path):self.path=path
        def poll(self):
            if transport_failure:raise RuntimeError('primary copy failed at transport')
            self.path.write_text(json.dumps(dict(ok=False,error='primary copy failed')))
            return 0
        def close(self):pass
    monkeypatch.setattr(native_weights,'NativeControlClient',Client)
    backend=SimpleNamespace(owner=SimpleNamespace(directory=tmp_path,socket_paths={'dit':tmp_path/'dit.sock'}),
        declared_preload=lambda _:None,prefetch_auxiliary=auxiliary)
    handle=native_weights.NativeWeightCopy(backend,Ticket('failed',ModelKey('h3','rev','a'*64)),
        native_weights.NativeCopySpec(('prefetch',)))
    try:
        assert entered.wait(5) and handle.poll() is None
        released.set();handle.auxiliary.result(timeout=5)
        with pytest.raises(RuntimeError,match='primary copy failed') as first:handle.poll()
        with pytest.raises(RuntimeError,match='primary copy failed') as second:handle.poll()
        assert first.value is second.value
    finally:
        released.set()
        if handle.auxiliary_pool is not None:handle.auxiliary_pool.shutdown(wait=True)


@pytest.mark.parametrize('outcome',['adopt','cancel','primary-failure','workspace-failure','active-gpu'])
def test_standard_copy_joins_gpu_complete_tail_preparation_before_adoption_or_retirement(monkeypatch,tmp_path,outcome):
    import core_infra.runtime.native_weights as native_weights
    from core_infra.runtime.weight_prefetch import DecodeWindow
    entered=threading.Event();released=threading.Event();discarded=[]
    auxiliary_released=threading.Event()
    def workspace(checkpoint):
        entered.set();assert released.wait(5)
        if outcome=='workspace-failure':raise RuntimeError('workspace failed')
        return {'weights_preserved':True,'plans_preserved':True}
    class Client:
        def __init__(self,socket,command,path):self.path=path
        def poll(self):
            if outcome=='primary-failure':raise RuntimeError('primary failed')
            self.path.write_text(json.dumps(dict(ok=True,details=dict(request_id='prepared',owner_pid=123,
                device_uuid='GPU-one',generation=1,recipe_sha256='a'*64,payload_verified=True,
                host_pinned_bytes=0,copy_complete=True,gpu_prepare_complete=True))))
            return 0
        def close(self):pass
    monkeypatch.setattr(native_weights,'NativeControlClient',Client)
    owner=SimpleNamespace(directory=tmp_path,socket_paths={'dit':tmp_path/'dit.sock'},
        identity=dict(owner_pid=123,device_uuid='GPU-one'),verify_identity=lambda _:None,
        release_idle_workspaces=workspace)
    backend=native_weights.NativeWeightBackend.standard(owner,'third-model',
        requirements=native_weights.WeightRequirements(100),payload=lambda _: {},
        requires_idle_workspace_release=True)
    if outcome=='workspace-failure':
        def auxiliary():
            assert auxiliary_released.wait(5)
            return {'copy_complete':True}
        backend.prefetch_auxiliary=auxiliary
    backend.discard=lambda:discarded.append('evicted')
    ticket=Ticket('prepared',ModelKey('third-model','revision','a'*64))
    window=DecodeWindow('source',123,'GPU-one',True,1000,0,0,0,source_gpu_complete=outcome!='active-gpu')
    handle=backend.start(ticket,backend.plan(ticket),window)
    try:
        if outcome=='active-gpu':
            ready=handle.poll()
            assert ready.copy_complete and not entered.is_set()
            assert 'framework_idle_workspaces_released' not in handle.adopt('prepared',ready)
            return
        assert entered.wait(5) and handle.poll() is None
        with pytest.raises(RuntimeError,match='adoption ticket'):handle.adopt('prepared',None)
        if outcome=='cancel':handle.abandon()
        assert not discarded and handle.poll() is None
        future=handle.workspace;released.set()
        try:future.result(timeout=5)
        except RuntimeError:assert outcome=='workspace-failure'
        if outcome=='workspace-failure':
            assert handle.poll() is None  # The other submitted native transfer still owns memory.
            auxiliary_released.set();handle.auxiliary.result(timeout=5)
        if outcome.endswith('failure'):
            with pytest.raises(RuntimeError,match='failed'):handle.poll()
            assert handle.ready is None
        else:
            ready=handle.poll()
            assert discarded==(['evicted'] if outcome=='cancel' else [])
            if outcome=='adopt':
                receipt=handle.adopt('prepared',ready)
                service=ResidentModelService(Base(),[],owner_factory=lambda *_:owner,host_budget_bytes=1000)
                service.native_owner=owner
                service.broker=SimpleNamespace(backends={'third-model':backend})
                owner.release_idle_workspaces=lambda _:pytest.fail('completed preparation was repeated at the head')
                handoff={'status':'ready','receipt':receipt}
                service.prepare_idle_workspaces({'ticket':ticket},lambda:None,handoff)
                assert handoff['idle_workspace_release']['weights_preserved'] and handoff['idle_workspaces_released']
    finally:
        released.set();auxiliary_released.set()
        if handle.auxiliary_pool is not None:handle.auxiliary_pool.shutdown(wait=True)


@pytest.mark.parametrize('complete',[False,True])
def test_declared_gpu_completion_is_propagated_only_in_admitted_windows(complete):
    from core_infra.runtime.weight_prefetch import DecodeWindow
    window=DecodeWindow('source',123,'GPU-one',True,1000,0,0,0)
    policy=DecodeWindowPolicy(20,geometries=frozenset({(8,8,9)}),source_gpu_complete=complete)
    assert policy.apply(window,'target',(8,8,9)).source_gpu_complete is complete
    assert policy.apply(window,'target',(16,8,9)) is None
    assert window.source_gpu_complete is False
    with pytest.raises(ValueError,match='explicit'):DecodeWindowPolicy(20,source_gpu_complete=1)


















@pytest.mark.parametrize('failure', ['identity','registration'])
def test_unpublished_framework_owner_is_retired_on_bootstrap_failure(failure):
    owner=Owner()
    class Adapter:
        workflows=('model',);windows={}
        def weights(self,*args):raise RuntimeError('registration failed')
    if failure=='identity':
        def establish(*args):raise RuntimeError('identity failed')
        owner.establish_identity=establish
    service=ResidentModelService(Base(),[Adapter()],owner_factory=lambda *args:owner,host_budget_bytes=100)
    with pytest.raises(RuntimeError,match='failed'):service.bootstrap(lambda:None)
    assert owner.retired and service.native_owner is None and service.broker is None














def test_cancelled_cpu_admission_joins_and_disposes_its_unpublished_inputs():
    entered,release,disposed=threading.Event(),threading.Event(),threading.Event()
    class Slow(Model):
        def admit(self,request,checkpoint):
            entered.set();release.wait(5)
            return super().admit(request,checkpoint)
        def dispose(self,admitted):disposed.set()
    async def exercise():
        model=Slow('slow');service=ResidentModelService(Base(),[model],owner_factory=lambda *_:Owner(),host_budget_bytes=1000)
        task=asyncio.create_task(service.generate_async({'workflow':'slow','id':'cpu'}))
        await asyncio.to_thread(entered.wait,5);task.cancel();await asyncio.sleep(0)
        assert not task.done() and not disposed.is_set()
        release.set()
        with pytest.raises(asyncio.CancelledError):await task
        assert disposed.is_set() and not service.tickets and service.native_owner is None
    asyncio.run(exercise())
















def test_native_copy_error_survives_the_cleanup_poll(monkeypatch,tmp_path):
    import core_infra.runtime.native_weights as native_weights
    class FailedClient:
        def __init__(self,path,args,target):self.target=target;self.polls=0
        def poll(self):
            self.polls+=1
            self.target.write_text(json.dumps({'ok':False,'error':'bank preload requires an idle lazy catalog owner'}))
            return 0
        def close(self):pass
    monkeypatch.setattr(native_weights,'NativeControlClient',FailedClient)
    backend=SimpleNamespace(owner=SimpleNamespace(directory=tmp_path,socket_paths={'dit':tmp_path/'dit.sock'}),
        declared_preload=lambda _:None)
    ticket=Ticket('failed-copy',ModelKey('h3','revision','a'*64))
    handle=native_weights.NativeWeightCopy(backend,ticket,native_weights.NativeCopySpec(('prefetch',)))
    with pytest.raises(RuntimeError,match='idle lazy catalog') as first:handle.poll()
    handle.abandon()
    with pytest.raises(RuntimeError,match='idle lazy catalog') as second:handle.poll()
    assert first.value is second.value and handle.client.polls==1 and not handle.path.exists()








class Delivering(Model):
    """A base whose native work reports release from its worker thread, then delivers."""
    def __init__(self,name,*,fail_delivery=()):
        super().__init__(name);self.order=[];self.fail_delivery=set(fail_delivery)
        self.uploading,self.uploaded=asyncio.Event(),asyncio.Event()
    async def generate(self,item,router,checkpoint,cancellation,handoff):
        from core_infra.runtime.resident_service import native_released
        request=item['admitted'].request['id'];checkpoint();self.order.append(('native',request))
        await asyncio.to_thread(native_released)
        if request in self.fail_delivery:raise RuntimeError('upload to storage failed')
        if request=='first':
            self.uploading.set();await self.uploaded.wait()
        self.order.append(('delivered',request));return {'workflow':self.name}


def test_native_release_admits_the_successor_while_the_first_request_uploads():
    async def exercise():
        owner=Owner();model=Delivering('h3')
        service=ResidentModelService(Base(),[model],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        first=asyncio.create_task(service.generate_async({'workflow':'h3','id':'first'}))
        await model.uploading.wait()
        # The released request no longer owns the head or appears as a lookahead successor.
        assert service.active is None and not service.tickets and not service.lock.locked()
        second=await asyncio.wait_for(service.generate_async({'workflow':'h3','id':'second'}),5)
        assert second['timing']['serial_head_released_early'] is True and not first.done()
        model.uploaded.set();result=await first
        assert model.order==[('native','first'),('native','second'),('delivered','second'),('delivered','first')]
        timing=result['timing']
        assert timing['serial_head_released_early'] is True
        assert 0<=timing['serial_head_seconds']<=timing['active_request_seconds']
        assert not owner.retired and not service.broken and model.disposed==['second','first']
        assert json.loads(service.health())['requests_served']==2
        await service.aclose()
    asyncio.run(exercise())


def test_delivery_failure_after_native_release_keeps_the_owner():
    async def exercise():
        owner=Owner();model=Delivering('h3',fail_delivery={'upload-fails'})
        service=ResidentModelService(Base(),[model],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        with pytest.raises(RuntimeError,match='upload to storage failed'):
            await service.generate_async({'workflow':'h3','id':'upload-fails'})
        assert not owner.retired and not service.broken and service.active is None and not service.tickets
        await service.generate_async({'workflow':'h3','id':'next'})
        assert not owner.retired and model.disposed==['upload-fails','next']
        await service.aclose()
    asyncio.run(exercise())


def test_release_after_native_can_be_disabled(monkeypatch):
    monkeypatch.setenv('RESIDENT_RELEASE_AFTER_NATIVE','0')
    async def exercise():
        owner=Owner();model=Delivering('h3')
        service=ResidentModelService(Base(),[model],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        first=asyncio.create_task(service.generate_async({'workflow':'h3','id':'first'}))
        await model.uploading.wait()
        assert service.lock.locked() and service.active is not None
        second=asyncio.create_task(service.generate_async({'workflow':'h3','id':'second'}))
        for _ in range(50):await asyncio.sleep(0)
        assert model.order==[('native','first')]
        model.uploaded.set();result=await first;await second
        assert result['timing']['serial_head_released_early'] is False
        assert model.order==[('native','first'),('delivered','first'),('native','second'),('delivered','second')]
        await service.aclose()
    asyncio.run(exercise())


def test_native_release_outside_an_admitted_request_is_a_no_op():
    from core_infra.runtime.resident_service import native_released
    assert native_released() is None


class Prefetching(Delivering):
    """A model that downloads inputs while queued; the framework owns the download's lifetime."""
    class Download:
        def __init__(self,request,log):self.request,self.log=request,log;log.append(('started',request))
        def close(self):self.log.append(('closed',self.request))
    def __init__(self,name):
        super().__init__(name);self.downloads=[]
    def prefetch_inputs(self,admitted,checkpoint):
        return self.Download(admitted.request['id'],self.downloads)


def test_queued_request_prefetches_inputs_before_it_owns_the_head():
    async def exercise():
        owner=Owner();model=Prefetching('h3')
        service=ResidentModelService(Base(),[model],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        first=asyncio.create_task(service.generate_async({'workflow':'h3','id':'first'}))
        await model.uploading.wait()
        second=asyncio.create_task(service.generate_async({'workflow':'h3','id':'second'}))
        while ('native','second') not in model.order:await asyncio.sleep(0)
        assert ('started','second') in model.downloads
        model.uploaded.set();await first;await second
        assert model.downloads[:2]==[('started','first'),('started','second')]
        assert sorted(model.downloads[2:])==[('closed','first'),('closed','second')]
        await service.aclose()
    asyncio.run(exercise())


def test_input_prefetch_starts_while_the_head_is_busy_and_can_be_disabled(monkeypatch):
    async def exercise(enabled):
        entered,release=asyncio.Event(),asyncio.Event();owner=Owner()
        first,second=Model('first',entered,release),Prefetching('second')
        service=ResidentModelService(Base(),[first,second],owner_factory=lambda *_:owner,host_budget_bytes=1000)
        active=asyncio.create_task(service.generate_async({'workflow':'first','id':'active'}))
        await entered.wait()
        queued=asyncio.create_task(service.generate_async({'workflow':'second','id':'queued'}))
        while len(service.tickets)<2:await asyncio.sleep(0)
        assert second.downloads==([('started','queued')] if enabled else [])
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):await queued
        # A cancelled queued request closes its download; the active request is untouched.
        assert second.downloads==([('started','queued'),('closed','queued')] if enabled else [])
        release.set();await active
        await service.aclose()
    asyncio.run(exercise(True))
    monkeypatch.setenv('RESIDENT_INPUT_PREFETCH','0')
    asyncio.run(exercise(False))
