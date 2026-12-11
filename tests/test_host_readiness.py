"""Verified host readiness is reusable across requests and GPU-only eviction."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
from core_infra.runtime.native_weights import NativeModelProtocol, NativePreloadComponent, NativePreloadPlan, NativeWeightBackend, WeightRequirements
from core_infra.runtime.weight_prefetch import DecodeWindowPolicy, ModelKey, Ticket

POLICY=dict(workers=24,chunk_bytes=32<<20,pinned_slots=4,budget_bytes=1664<<20)


def preload_plan(selection,world=1):
    canonical=json.dumps(selection,sort_keys=True,separators=(',',':'))
    # Every physical rank supplies its inventory even when the test changes
    # only a cache key, lifetime or device ordering.
    components=tuple(NativePreloadComponent(name,priority,1,size,
        hashlib.sha256((canonical+'/'+name).encode()).hexdigest(),tuple(POLICY.values()),(name,),
        scope='after_first_dit' if name=='decoder' else 'before_first_dit')
        for name,priority,size in (('encoder',0,20),('dit',1,60),('decoder',2,20)))
    return NativePreloadPlan(components,tuple(components for _ in range(world-1)))


def warm_inventory(selection,device_uuid='GPU-0'):
    plan=preload_plan(selection)
    return dict(schema='native-preload-inventory-v1',dispatch_order=[c.name for c in plan.components],
        components=[dict(name=c.name,priority=c.priority,tensor_count=c.tensor_count,payload_bytes=c.payload_bytes,
            manifest_sha256=c.manifest_sha256,reader_policy=dict(POLICY),device_uuid=device_uuid,host_ready=True,
            verified_tensor_count=c.tensor_count,verified_payload_bytes=c.payload_bytes) for c in plan.components])


class Owner:
    def __init__(self,world=1):
        self.identity=dict(owner_pid=100,owner_instance='root-lifetime',device_uuid='GPU-0',devices=[
            dict(owner_pid=100+i,owner_instance=f'rank-{i}',device_uuid=f'GPU-{i}') for i in range(world)])
        # The root and rank-zero declarations identify the same process.
        self.identity['devices'][0]['owner_instance']=self.identity['owner_instance']
        self.calls=[];self.observed=0;self.bad=None;self.retired=False;self.during_warm=None;self.host_bytes=100
    def observe(self):
        self.observed+=1
        if self.retired:raise RuntimeError('owner retired')
    def verify_identity(self,value):
        for key in ('owner_pid','owner_instance','device_uuid','devices'):
            if value.get(key)!=self.identity[key]:raise RuntimeError('owner identity changed')
    def rpc(self,command,checkpoint=lambda:None):
        request=json.loads(command[-1]);self.calls.append(request)
        checkpoint()
        if self.during_warm is not None:self.during_warm()
        value=dict(deepcopy(self.identity),host_pinned_bytes=self.host_bytes,host_weights_ready=True,
            reader_policy=dict(POLICY),generation=7,
            preload_inventory=warm_inventory({k:v for k,v in request.items() if k!='op'}))
        if len(self.identity['devices'])>1:
            value['rank_receipts']=[dict(device,host_weights_ready=True,reader_policy=dict(POLICY),
                preload_inventory=warm_inventory({k:v for k,v in request.items() if k!='op'},device['device_uuid']))
                for device in self.identity['devices']]
            value['preload_inventory']=deepcopy(value['rank_receipts'][0]['preload_inventory'])
            value['all_ranks_completed']=True
        if self.bad=='loader':value['host_weights_ready']=False
        if self.bad=='policy':
            value['reader_policy']['workers']=1
            for row in value['preload_inventory']['components']:row['reader_policy']['workers']=1
        if self.bad=='identity':value['owner_instance']='stale-owner'
        return value


def binding(owner,selection=None):
    selection={'profile':'A'} if selection is None else selection
    return NativeWeightBackend.standard(owner,'declared',requirements=WeightRequirements(100,pinned_host_bytes=200),
        payload=lambda _:dict(selection),protocol=NativeModelProtocol('admitted-loader',len(owner.identity['devices']),
            ('encoder','dit','decoder'),frozenset({'decode'}),('host_weights_ready',),True),
        preload_plan=lambda _:preload_plan(dict(selection),len(owner.identity['devices'])))


def ticket(name='request',revision='revision',recipe='a'*64):
    return Ticket(name,ModelKey('declared',revision,recipe))


def test_same_selection_reuses_original_host_proof_after_gpu_eviction():
    owner=Owner();backend=binding(owner)
    first=backend.preload(ticket('startup'));backend.discard_primary()
    second=backend.preload(ticket('next-request'))
    assert [r['op'] for r in owner.calls]==['warm','evict']
    a,b=(v['framework_host_readiness'] for v in (first,second))
    assert not a['cache_hit'] and a['native_warm_called']
    assert b['cache_hit'] and not b['native_warm_called'] and owner.observed==1
    for key in ('validation_id','validation_started_monotonic_ns','validation_completed_monotonic_ns','validation_seconds'):
        assert a[key]==b[key]
    assert second['generation']==first['generation']==7
    assert b['lookup_started_monotonic_ns']>=a['validation_completed_monotonic_ns']


@pytest.mark.parametrize('changed',['selection','revision','recipe','root-pid','root-lifetime','peer-pid','peer-lifetime','device-order'])
def test_changed_immutable_selection_model_or_rank_lifetime_requires_warm(changed):
    owner=Owner(2);selection={'profile':'A'};backend=binding(owner,selection)
    backend.preload(ticket('startup'));next_ticket=ticket('next')
    if changed=='selection':selection['profile']='B'
    elif changed=='revision':next_ticket=ticket('next',revision='revision2')
    elif changed=='recipe':next_ticket=ticket('next',recipe='b'*64)
    elif changed=='root-pid':owner.identity['owner_pid']=200;owner.identity['devices'][0]['owner_pid']=200
    elif changed=='root-lifetime':owner.identity['owner_instance']='new-root';owner.identity['devices'][0]['owner_instance']='new-root'
    elif changed=='peer-pid':owner.identity['devices'][1]['owner_pid']=201
    elif changed=='peer-lifetime':owner.identity['devices'][1]['owner_instance']='new-peer'
    elif changed=='device-order':
        owner.identity['devices'].reverse();owner.identity.update({k:owner.identity['devices'][0][k] for k in ('owner_pid','owner_instance','device_uuid')})
    value=backend.preload(next_ticket)
    assert len(owner.calls)==2 and not value['framework_host_readiness']['cache_hit']


def test_selection_dictionary_order_is_not_a_new_host_selection():
    owner=Owner();selection={'profile':'A','branch':'i2v'};backend=binding(owner,selection)
    backend.preload(ticket('one'));selection.clear();selection.update(branch='i2v',profile='A')
    assert backend.preload(ticket('two'))['framework_host_readiness']['cache_hit']
    assert len(owner.calls)==1


def test_force_revalidation_calls_native_and_refreshes_original_provenance():
    owner=Owner();backend=binding(owner)
    a=backend.preload(ticket('startup'))
    b=backend.preload(ticket('control'),force_revalidate=True)
    c=backend.preload(ticket('served'))
    assert len(owner.calls)==2
    assert b['framework_host_readiness']['force_revalidated']
    assert not b['framework_host_readiness']['cache_hit'] and b['framework_host_readiness']['native_warm_called']
    assert b['framework_host_readiness']['validation_id']!=a['framework_host_readiness']['validation_id']
    assert c['framework_host_readiness']['validation_id']==b['framework_host_readiness']['validation_id']
    assert c['framework_host_readiness']['cache_hit'] and not c['framework_host_readiness']['force_revalidated']


@pytest.mark.parametrize('bad',['loader','policy','identity'])
def test_failed_forced_validation_cannot_reuse_the_previous_proof(bad):
    owner=Owner();backend=binding(owner);backend.preload(ticket())
    owner.bad=bad
    with pytest.raises(RuntimeError):backend.preload(ticket('forced'),force_revalidate=True)
    owner.bad=None
    assert not backend.preload(ticket('retry'))['framework_host_readiness']['cache_hit']
    assert len(owner.calls)==3


@pytest.mark.parametrize('phase',['before','native','after'])
def test_cancelled_warm_never_publishes_a_cache_entry(phase):
    owner=Owner();backend=binding(owner);checks=0
    def checkpoint():
        nonlocal checks
        checks+=1
        if (phase=='before' and checks==1) or (phase=='native' and checks==3) or (phase=='after' and checks==4):
            raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError,match='cancelled'):backend.preload(ticket('cancelled'),checkpoint)
    assert not backend.preload(ticket('retry'))['framework_host_readiness']['cache_hit']
    assert len(owner.calls)==(1 if phase=='before' else 2)


def test_host_receipt_return_is_independent_of_the_cached_proof():
    owner=Owner();backend=binding(owner);first=backend.preload(ticket('first'))
    first['reader_policy']['workers']=1;first['framework_protocol']['component_order'].append('corrupt')
    first['framework_host_readiness']['validation_id']='forged';first['devices'][0]['owner_instance']='forged'
    second=backend.preload(ticket('second'))
    assert second['reader_policy']==POLICY
    assert second['framework_protocol']['component_order']==['encoder','dit','decoder']
    assert second['framework_host_readiness']['validation_id']!='forged'
    assert second['devices'][0]['owner_instance']=='root-lifetime' and len(owner.calls)==1


def test_reusing_an_earlier_host_receipt_does_not_reduce_retained_byte_accounting():
    owner=Owner();selection={'profile':'A'};backend=binding(owner,selection)
    backend.preload(ticket('A'));owner.host_bytes=150;selection['profile']='B'
    backend.preload(ticket('B'));assert backend.host_pinned_bytes==150
    selection['profile']='A';old=backend.preload(ticket('A-again'))
    assert old['framework_host_readiness']['cache_hit'] and old['host_pinned_bytes']==100
    assert backend.host_pinned_bytes==150


def test_cached_host_proof_still_checks_the_owner_is_alive():
    owner=Owner();backend=binding(owner);backend.preload(ticket())
    owner.retired=True
    with pytest.raises(RuntimeError,match='owner retired'):backend.preload(ticket('next'))
    owner.retired=False
    assert not backend.preload(ticket('retry'))['framework_host_readiness']['cache_hit']


def test_selection_mutation_during_validation_does_not_publish_readiness():
    owner=Owner();selection={'profile':'A'};backend=binding(owner,selection)
    owner.during_warm=lambda:selection.update(profile='B')
    with pytest.raises(RuntimeError,match='immutable selection changed'):backend.preload(ticket())
    owner.during_warm=None
    assert not backend.preload(ticket('retry'))['framework_host_readiness']['cache_hit']


def test_missing_owner_lifetime_never_enables_host_proof_reuse():
    owner=Owner();owner.identity['owner_instance']=None;backend=binding(owner)
    first=backend.preload(ticket('one'));second=backend.preload(ticket('two'))
    assert not first['framework_host_readiness']['cache_eligible']
    assert not second['framework_host_readiness']['cache_hit'] and len(owner.calls)==2


def test_cached_proof_does_not_bypass_changed_reader_policy():
    owner=Owner();backend=binding(owner);backend.preload(ticket())
    backend._reader_policy={**POLICY,'workers':1}
    with pytest.raises(RuntimeError,match='reader policy'):backend.preload(ticket('next'))


def test_standard_registration_seals_the_host_selection_provider():
    owner=Owner();backend=binding(owner)
    backend._host_selection=lambda _:dict(profile='unreviewed')
    with pytest.raises(TypeError,match='sealed standard weight transport'):
        backend.validate_registration(SimpleNamespace(windows={'decode':DecodeWindowPolicy(0)},startup=lambda:[]))


def test_force_revalidation_argument_is_explicitly_boolean():
    owner=Owner();backend=binding(owner)
    with pytest.raises(ValueError,match='explicitly boolean'):backend.preload(ticket(),force_revalidate=1)
    assert not owner.calls
