"""The driver JIT cache kept on a Volume: one archive per driver and GPU, restored whole or not at all."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core_infra.runtime import jit_cache

KEY = '620.70.10-nvidia-b200'


@pytest.fixture
def host(monkeypatch):
    monkeypatch.delenv('CUDA_CACHE_PATH', raising=False)
    monkeypatch.setattr(jit_cache, 'host_key', lambda: KEY)


def fill(state, files):
    for name, data in files.items():
        path = Path(state['directory'], name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


@pytest.mark.parametrize('listing, key', [
    ('620.70.10, NVIDIA B200\n620.70.10, NVIDIA B200\n', '620.70.10-nvidia-b200'),
    ('610.57.04, NVIDIA B300 SXM6 AC\n', '610.57.04-nvidia-b300-sxm6-ac'),
    ('620.70.10, NVIDIA B200\n620.70.10, NVIDIA H200\n', None),  # mixed GPUs share no archive
    ('', None),
    ('../x, NVIDIA B200\n', None),
])
def test_host_key_names_one_driver_and_gpu_model(monkeypatch, listing, key):
    monkeypatch.setattr(jit_cache.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=listing))
    assert jit_cache.host_key() == key


def test_host_without_nvidia_smi_has_no_key(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError('nvidia-smi')
    monkeypatch.setattr(jit_cache.subprocess, 'run', missing)
    assert jit_cache.host_key() is None


def test_first_host_starts_empty_and_saves_what_the_driver_compiled(host, tmp_path):
    root = tmp_path / 'volume/cuda-jit-cache'
    state = jit_cache.restore(root, tmp_path / 'first')
    assert state['state'] == 'missing'
    assert state['environment'] == {'CUDA_CACHE_PATH': str(tmp_path / 'first'),
                                    'CUDA_CACHE_MAXSIZE': str(4 << 30)}
    assert jit_cache.save(state) is False  # nothing compiled yet: nothing written
    assert not root.exists()
    fill(state, {'index': b'i' * 10, 'a/b/kernel': b'k' * 100})
    assert jit_cache.save(state) is True
    record = json.loads((root / f'{KEY}.json').read_text())
    assert record['files'] == 2 and [p.name for p in (root / KEY).iterdir()] == [f"{record['sha256']}.tar"]
    assert jit_cache.save(state) is False  # unchanged since the last save

    again = jit_cache.restore(root, tmp_path / 'second')
    assert again['state'] == 'restored' and again['sha256'] == record['sha256']
    assert (tmp_path / 'second/a/b/kernel').read_bytes() == b'k' * 100
    assert jit_cache.report(again).keys() == {'state', 'key', 'sha256', 'bytes', 'seconds'}


def test_a_later_run_that_compiles_more_replaces_the_archive(host, tmp_path):
    root = tmp_path / 'cache'
    first = jit_cache.restore(root, tmp_path / 'one')
    fill(first, {'index': b'1', 'k1': b'one'})
    jit_cache.save(first)
    old = json.loads((root / f'{KEY}.json').read_text())['sha256']
    second = jit_cache.restore(root, tmp_path / 'two')
    fill(second, {'index': b'12', 'k2': b'two'})  # the driver adds a kernel and rewrites its index
    assert jit_cache.save(second) is True
    new = json.loads((root / f'{KEY}.json').read_text())['sha256']
    assert new != old and [p.name for p in (root / KEY).iterdir()] == [f'{new}.tar']
    third = jit_cache.restore(root, tmp_path / 'three')
    assert {name for name in jit_cache.listing(tmp_path / 'three')} == {'index', 'k1', 'k2'}


def test_damaged_archive_is_discarded_and_the_driver_compiles_again(host, tmp_path):
    root = tmp_path / 'cache'
    state = jit_cache.restore(root, tmp_path / 'one')
    fill(state, {'index': b'1', 'kernel': b'compiled'})
    jit_cache.save(state)
    archive = next((root / KEY).glob('*.tar'))
    data = bytearray(archive.read_bytes())
    data[-1] ^= 1
    archive.write_bytes(bytes(data))
    damaged = jit_cache.restore(root, tmp_path / 'two')
    assert damaged['state'] == 'rejected' and damaged['files'] == {}
    assert damaged['environment']['CUDA_CACHE_PATH'] == str(tmp_path / 'two')


def test_other_drivers_keep_their_own_archive(host, tmp_path, monkeypatch):
    root = tmp_path / 'cache'
    state = jit_cache.restore(root, tmp_path / 'one')
    fill(state, {'index': b'1'})
    jit_cache.save(state)
    monkeypatch.setattr(jit_cache, 'host_key', lambda: '620.70.06-nvidia-b200')
    assert jit_cache.restore(root, tmp_path / 'two')['state'] == 'missing'


def test_explicit_cache_path_and_hosts_without_a_gpu_are_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_CACHE_PATH', str(tmp_path / 'mine'))
    state = jit_cache.restore(tmp_path / 'cache')
    assert state['state'] == 'external' and state['environment'] == {} and jit_cache.save(state) is False
    monkeypatch.delenv('CUDA_CACHE_PATH')
    monkeypatch.setattr(jit_cache, 'host_key', lambda: None)
    state = jit_cache.restore(tmp_path / 'cache')
    assert state['state'] == 'no_gpu' and state['environment'] == {} and jit_cache.save(state) is False
    assert not (tmp_path / 'cache').exists()


def test_unpack_reports_a_truncated_archive(tmp_path):
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src/kernel').write_bytes(b'x' * 100_000)
    subprocess.run(['tar', '-C', str(tmp_path / 'src'), '-cf', str(tmp_path / 'a.tar'), '.'], check=True)
    (tmp_path / 'cut.tar').write_bytes((tmp_path / 'a.tar').read_bytes()[:20_000])
    (tmp_path / 'out').mkdir()
    assert jit_cache.unpack(tmp_path / 'cut.tar', tmp_path / 'out') is None


def test_cold_start_samples_record_only_a_driver_without_an_archive(host, tmp_path):
    root = tmp_path / 'cache'
    first = jit_cache.restore(root, tmp_path / 'one')
    fill(first, {'index': b'1', 'kernel': b'compiled'})
    assert jit_cache.save(first, first_only=True) is True  # this driver had none: record it
    later = jit_cache.restore(root, tmp_path / 'two')
    fill(later, {'index': b'12', 'other': b'more'})
    assert jit_cache.save(later, first_only=True) is False  # restored: ordinary runs add the rest
    assert jit_cache.save(later) is True


def test_unreadable_archive_counts_as_rejected(host, tmp_path, monkeypatch):
    root = tmp_path / 'cache'
    state = jit_cache.restore(root, tmp_path / 'one')
    fill(state, {'index': b'1'})
    jit_cache.save(state)
    def gone(*args, **kwargs):
        raise FileNotFoundError('replaced meanwhile')
    monkeypatch.setattr(jit_cache, 'unpack', gone)
    again = jit_cache.restore(root, tmp_path / 'two')
    assert again['state'] == 'rejected' and jit_cache.listing(tmp_path / 'two') == {}
    fill(again, {'index': b'1'})
    assert jit_cache.save(again, first_only=True) is True
