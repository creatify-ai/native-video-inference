"""Capacity progress is useful without publishing incomplete model readiness."""
from copy import deepcopy
from dataclasses import replace
import threading
from types import SimpleNamespace

import pytest

from test_preload_contract import backend_fixture, install_native_client, receipt
from core_infra.runtime.weight_prefetch import DecodeWindow, Ticket, WeightPrefetchBroker
from core_infra.runtime.resident_service import ResidentModelService


def window(capacity):
    return DecodeWindow('source',123,'GPU-0',True,capacity,0,0,200)


def partial_reply(plan, selected):
    value=receipt(plan)
    value['gpu_prepare_complete']=False
    value['preload_inventory']['dispatch_order']=list(selected)
    total=0
    for row in value['preload_inventory']['components']:
        if row['name'] in selected:total+=row['payload_bytes']
        else:
            for field in ('resident_tensor_count','resident_payload_bytes','uploaded_tensor_count','uploaded_payload_bytes','reused_tensor_count','reused_payload_bytes'):
                row[field]=0
            row['copy_complete']=False
    value['device_bytes_uploaded']=total
    return value


def test_capacity_selects_fitting_components_in_priority_order(tmp_path):
    backend,_,ticket,_,_,_=backend_fixture(tmp_path)
    backend.protocol=replace(backend.protocol,component_preload=True)
    plan=backend.plan_for_capacity(ticket,64)
    assert plan.components==('wav2vec','t5') and plan.device_bytes==40
    assert backend.plan_for_capacity(ticket,8).device_bytes==160


def test_partial_copy_keeps_the_ticket_queued_until_remaining_weights_are_ready(tmp_path,monkeypatch):
    backend,owner,ticket,declared,_,state=backend_fixture(tmp_path)
    backend.protocol=replace(backend.protocol,component_preload=True)
    owner.copy_reply=partial_reply(declared,('wav2vec','t5'))
    install_native_client(monkeypatch,owner,state)
    broker=WeightPrefetchBroker(123,'GPU-0');broker.register(ticket.model.family,backend);broker.enqueue(ticket)
    assert broker.open_decode_window(window(64))
    assert broker.poll() is None
    assert broker.pending is None and broker.queue==[ticket]
    assert set(backend._resident_components)=={'wav2vec','t5'}
    assert [e['event'] for e in broker.events]==['started','partial_ready']
    owner.copy_reply=receipt(declared);owner.copy_reply['generation']=2
    for row in owner.copy_reply['preload_inventory']['components']:
        if row['name'] in ('wav2vec','t5'):
            row['uploaded_tensor_count']=row['uploaded_payload_bytes']=0
            row['reused_tensor_count']=row['tensor_count'];row['reused_payload_bytes']=row['payload_bytes']
    owner.copy_reply['device_bytes_uploaded']=120
    owner.copy_reply['preload_inventory']['dispatch_order']=['clip','vae','dit']
    assert broker.open_decode_window(window(120))
    ready=broker.adopt(ticket)
    assert ready.status=='ready' and ready.payload['device_bytes_uploaded']==120
    assert not broker.queue and ready.payload['framework_protocol']['preload_inventory_verified']


def test_partial_copy_cannot_claim_a_nonselected_upload(tmp_path,monkeypatch):
    backend,owner,ticket,declared,_,state=backend_fixture(tmp_path)
    backend.protocol=replace(backend.protocol,component_preload=True)
    owner.copy_reply=receipt(declared);owner.copy_reply['gpu_prepare_complete']=False
    install_native_client(monkeypatch,owner,state)
    handle=backend.start(ticket,backend.plan_for_capacity(ticket,64),window(64))
    with pytest.raises(RuntimeError,match='outside the admitted capacity'):handle.poll()
    assert handle.ready is None


def test_cancelling_a_partial_copy_reaps_only_its_target_weights(tmp_path,monkeypatch):
    backend,owner,ticket,declared,_,state=backend_fixture(tmp_path)
    backend.protocol=replace(backend.protocol,component_preload=True)
    owner.copy_reply=partial_reply(declared,('wav2vec','t5'))
    install_native_client(monkeypatch,owner,state)
    broker=WeightPrefetchBroker(123,'GPU-0');broker.register(ticket.model.family,backend);broker.enqueue(ticket)
    assert broker.open_decode_window(window(64))
    broker.cancel(ticket.request_id);assert broker.poll() is None
    assert state['evictions']==1 and not backend._resident_components
    assert broker.pending is None and not broker.queue


def test_same_model_lookahead_does_not_submit_or_reclaim_weights(tmp_path):
    _,_,ticket,_,_,_=backend_fixture(tmp_path)
    service=object.__new__(ResidentModelService)
    service.ticket_lock=threading.RLock();service.active=dict(ticket=Ticket('active',ticket.model),alive=True)
    service.window_phase='vae';service.window_geometry=(1,1,1)
    successor=dict(ticket=ticket,alive=True,bound=True)
    service._successor=lambda:successor
    service.broker=SimpleNamespace(poll=lambda:None,queue=[])
    # No owner or backend is supplied: touching weight state would fail.
    assert service.poll() is False and not service.broker.queue
