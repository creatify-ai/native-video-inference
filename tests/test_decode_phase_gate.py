import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest
from core_infra.runtime.phase_gate import DecodePhaseGate, SCHEMA
from core_infra.runtime.resident_service import ResidentModelService
from core_infra.runtime.weight_prefetch import DecodeWindowPolicy


@pytest.fixture
def root():
    with tempfile.TemporaryDirectory(prefix='pg-', dir='/tmp') as directory:
        yield Path(directory)


def message(gate, **changes):
    return (json.dumps(dict(schema=SCHEMA, token=gate.token, stage=gate.stage,
        geometry=gate.geometry, **changes)) + '\n').encode()


def peer(gate):
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(1)
    client.connect(str(gate.path))
    return client


def test_decoder_continues_after_submission_while_copy_is_unfinished(root):
    copy_complete = threading.Event()
    order = []
    def submit():
        order.append('copy-submitted')
    gate = DecodePhaseGate(root, 'decode', (768, 768, 124), submit)
    with peer(gate) as client:
        client.sendall(message(gate))
        assert gate.poll()
        reply = json.loads(client.recv(1024))
        assert reply == dict(schema=SCHEMA, token=gate.token, continued=True)
        order.append('decoder-allocated')
        assert order == ['copy-submitted', 'decoder-allocated'] and not copy_complete.is_set()
    assert gate.completed and gate.closed and not gate.path.exists()
    assert gate.poll() is False
    gate.close()


@pytest.mark.parametrize('changed', ['token', 'stage', 'geometry'])
def test_another_request_cannot_open_the_source_window(root, changed):
    calls = []
    gate = DecodePhaseGate(root, 'decode', (768, 768, 124), lambda: calls.append(True))
    value = dict(schema=SCHEMA, token=gate.token, stage=gate.stage, geometry=gate.geometry)
    value[changed] = [768, 1376, 124] if changed == 'geometry' else 'another'
    try:
        with peer(gate) as client:
            client.sendall((json.dumps(value) + '\n').encode())
            with pytest.raises(RuntimeError, match='admitted request'):
                gate.poll()
            gate.close()
            assert client.recv(1) == b'' and not calls
    finally:
        gate.close()


def test_fragmented_header_waits_without_submitting_and_cancel_closes_peer(root):
    calls = []
    gate = DecodePhaseGate(root, 'decode', (768, 768, 124), lambda: calls.append(True))
    with peer(gate) as client:
        raw = message(gate)
        client.sendall(raw[:12])
        assert gate.poll() is False and not calls
        gate.close()
        assert client.recv(1) == b'' and not gate.path.exists()


def test_failed_submission_cannot_acknowledge_native_decode(root):
    def fail():
        raise RuntimeError('submitted copy failed')
    gate = DecodePhaseGate(root, 'decode', (768, 768, 124), fail)
    with peer(gate) as client:
        client.sendall(message(gate))
        with pytest.raises(RuntimeError, match='submitted copy failed'):
            gate.poll()
        gate.close()
        assert client.recv(1) == b'' and not gate.completed


def test_oversized_frame_is_rejected_before_submission(root):
    calls = []
    gate = DecodePhaseGate(root, 'decode', (768, 768, 124), lambda: calls.append(True))
    try:
        with peer(gate) as client:
            client.sendall(b'x' * 1025)
            with pytest.raises(RuntimeError, match='exceeds its bound'):
                gate.poll()
            assert not calls
    finally:
        gate.close()


def framework():
    service = ResidentModelService.__new__(ResidentModelService)
    service.base = SimpleNamespace(closed=threading.Event(), broken=False)
    service.ticket_lock = threading.RLock()
    policy = DecodeWindowPolicy(18 << 30, geometries=frozenset({(768, 768, 124)}))
    service.active = dict(alive=True, ticket=SimpleNamespace(request_id='source'),
        adapter=SimpleNamespace(windows={'terminal': policy}))
    service.broker = SimpleNamespace(windows={'terminal': policy}, events=[], pending=None)
    service.window = lambda *args, **kwargs: True
    return service


def test_framework_keeps_unknown_geometry_closed_and_binds_its_source_lifetime(root):
    service = framework()
    assert service.decode_phase_gate(root, 'terminal', geometry=(768, 1376, 124)) is None
    gate = service.decode_phase_gate(root, 'terminal', geometry=(768, 768, 124))
    with peer(gate) as client:
        client.sendall(message(gate))
        service.active['alive'] = False
        with pytest.raises(RuntimeError, match='retired source request'):
            gate.poll()
        gate.close()
        assert client.recv(1) == b'' and not service.broker.events


def test_framework_records_submission_without_waiting_for_copy_completion(root):
    service = framework()
    gate = service.decode_phase_gate(root, 'terminal', geometry=(768, 768, 124))
    with peer(gate) as client:
        client.sendall(message(gate))
        assert gate.poll()
        assert json.loads(client.recv(1024))['continued'] is True
    event, = service.broker.events
    assert event['source_request_id'] == 'source' and event['phase'] == 'terminal'
    assert event['waited_for_dma_completion'] is False and event['copy_started'] is True


def test_before_decode_cannot_claim_all_source_gpu_work_completed(root):
    service = framework()
    service.broker.windows['terminal'] = DecodeWindowPolicy(0, source_gpu_complete=True)
    with pytest.raises(ValueError, match='cannot declare completed GPU work'):
        service.decode_phase_gate(root, 'terminal', geometry=(768, 768, 124))




