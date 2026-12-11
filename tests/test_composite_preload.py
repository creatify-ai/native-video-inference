"""Separate native owners cannot skip the shared priority/readiness barrier."""
from copy import deepcopy
from dataclasses import replace
import threading
import time

import pytest
from test_preload_contract import backend_fixture,install_native_client,receipt
from core_infra.runtime.native_weights import NativeWeightBackend,WeightRequirements
from core_infra.runtime.weight_prefetch import DecodeWindow,PartialWeights,WeightPrefetchBroker


def fixture(tmp_path,monkeypatch,*,gate=None,reserved=None,loading=False):
    original,owner,ticket,plan,_,state=backend_fixture(tmp_path)
    whole=receipt(plan);aux=deepcopy(whole)
    aux['preload_inventory']['components']=aux['preload_inventory']['components'][:1]
    aux['preload_inventory']['dispatch_order']=['wav2vec'];aux['device_bytes_uploaded']=16
    owner.copy_reply=deepcopy(whole)
    owner.copy_reply['preload_inventory']['components']=owner.copy_reply['preload_inventory']['components'][1:]
    owner.copy_reply['preload_inventory']['dispatch_order']=list(owner.copy_reply['preload_inventory']['dispatch_order'][1:])
    owner.copy_reply['device_bytes_uploaded']=144
    def restore():
        if gate is not None:gate.wait(5)
        value=deepcopy(aux)
        if reserved is not None:
            if not reserved['bytes']:
                row=value['preload_inventory']['components'][0]
                row['uploaded_tensor_count']=row['uploaded_payload_bytes']=0
                row['reused_tensor_count']=row['tensor_count'];row['reused_payload_bytes']=row['payload_bytes']
                value['preload_inventory']['dispatch_order']=[];value['device_bytes_uploaded']=0
            reserved['bytes']=0
        return value
    backend=NativeWeightBackend.standard(owner,ticket.model.family,
        requirements=WeightRequirements(144,pinned_host_bytes=200,auxiliary_device_bytes=16),
        payload=lambda _:dict(profile='five-small-archives'),
        protocol=replace(original.protocol,component_preload=True),preload_plan=lambda _:plan,
        auxiliary_inventory=lambda:deepcopy(aux),auxiliary_components=('wav2vec',),
        prefetch_auxiliary=restore,on_activate=lambda _:None,auxiliary_device_reservation=lambda:0 if reserved is None else reserved['bytes'],
        auxiliary_loading=lambda:loading)
    install_native_client(monkeypatch,owner,state)
    return backend,owner,ticket,plan,state


def complete(handle):
    until=time.monotonic()+5
    while time.monotonic()<until:
        value=handle.poll()
        if value is not None:return value
        time.sleep(.001)
    raise AssertionError('native preload did not complete')


def test_encoder_completes_before_primary_dispatch_and_actual_inventories_are_joined(tmp_path,monkeypatch):
    gate=threading.Event();backend,owner,ticket,plan,state=fixture(tmp_path,monkeypatch,gate=gate)
    window=DecodeWindow('source',123,'GPU-0',True,1000,0,0,200)
    handle=backend.start(ticket,backend.plan(ticket),window)
    assert handle.client is None and handle.poll() is None
    gate.set();ready=complete(handle)
    assert ready.gpu_prepare_complete and handle.receipt['device_bytes_uploaded']==160
    assert handle.receipt['framework_protocol']['preload_inventory_verified']
    assert handle.receipt['preload_inventory']['dispatch_order']==['wav2vec','t5','clip','vae','dit']
    assert backend.resident_device_bytes()==144  # Auxiliary residency is not a second primary credit.


def test_auxiliary_quantity_mismatch_cannot_publish_ready(tmp_path,monkeypatch):
    backend,owner,ticket,plan,state=fixture(tmp_path,monkeypatch)
    original=backend.prefetch_auxiliary
    def wrong():
        reply=original();reply['preload_inventory']['components'][0]['tensor_count']+=1;return reply
    backend.prefetch_auxiliary=wrong
    handle=backend.start(ticket,backend.plan(ticket),DecodeWindow('source',123,'GPU-0',True,1000,0,0,200))
    with pytest.raises(RuntimeError,match='quantity differs'):complete(handle)
    assert handle.ready is None


def test_capacity_limited_external_encoder_publishes_only_partial_progress(tmp_path,monkeypatch):
    reserved={'bytes':16};backend,owner,ticket,plan,state=fixture(tmp_path,monkeypatch,reserved=reserved)
    broker=WeightPrefetchBroker(123,'GPU-0');broker.register(ticket.model.family,backend);broker.enqueue(ticket)
    window=DecodeWindow('source',123,'GPU-0',True,20,0,0,200)
    assert broker.open_decode_window(window)
    complete(broker.pending.handle)
    assert broker.poll() is None and broker.pending is None and broker.queue==[ticket]
    partial=[e for e in broker.events if e['event']=='partial_ready'][0]
    assert partial['components']==['wav2vec'] and not partial['receipt']['gpu_prepare_complete']
    assert backend._resident_components.keys()=={'wav2vec'}
    assert backend.resident_device_bytes()==0
    assert broker.open_decode_window(DecodeWindow('source',123,'GPU-0',True,144,0,0,200))
    complete(broker.pending.handle)
    ready=broker.adopt(ticket)
    assert ready.status=='ready' and ready.payload['device_bytes_uploaded']==144


def test_cold_loading_auxiliary_is_neither_awaited_nor_merged_into_primary_readiness(tmp_path,monkeypatch):
    gate=threading.Event();backend,owner,ticket,plan,state=fixture(tmp_path,monkeypatch,gate=gate,loading=True)
    handle=backend.start(ticket,backend.plan(ticket),DecodeWindow('source',123,'GPU-0',True,1000,0,0,200))
    # The encoder owner still holds its cold load (gate closed); the primary copy is ready alone.
    assert handle.client is not None and handle.auxiliary is None
    ready=complete(handle)
    assert ready.gpu_prepare_complete and handle.receipt['auxiliary_weights_loading'] is True
    assert [r['name'] for r in handle.receipt['preload_inventory']['components']]==['t5','clip','vae','dit']
    assert handle.receipt['device_bytes_uploaded']==144
