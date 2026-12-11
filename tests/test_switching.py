"""CPU tests of the real-time switching registrations (switching/): no GPU, weights or native owner."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from switching import compose
from switching.ltx25 import LTX25
from switching.owner import SwitchOwner
from switching.wan21 import Wan21


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png(path, width, height):
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    raw = b''.join(b'\x00' + bytes(3 * width) for _ in range(height))
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def wan_inputs(tmp_path):
    prepared, checkpoint = tmp_path / 'prepared', tmp_path / 'checkpoint'
    tensors = {'t5.a': 300, 't5.b': 10, 'clip.visual.a': 7, 'clip.textual.unused': 5, 'vae.a': 1, 'dit.b': 256, 'dit.a': 256}
    digest = write(prepared / 'manifest.json', {'tensors': {k: {'bytes': v} for k, v in tensors.items()}})
    (checkpoint / 'google/umt5-xxl').mkdir(parents=True)
    (checkpoint / 'google/umt5-xxl/tokenizer.json').write_text('{}')
    image = tmp_path / 'example.png'
    png(image, 1280, 720)
    (tmp_path / 'libwan21_native.so').write_bytes(b'wan')
    return prepared, checkpoint, digest, image


def compose_wan(tmp_path, library=b'wan'):
    prepared, checkpoint, digest, image = wan_inputs(tmp_path)
    (tmp_path / 'libwan21_native.so').write_bytes(library)
    out = tmp_path / 'out'
    out.mkdir(exist_ok=True)
    request = {'prompt': 'p', 'seed': 42, 'sample_steps': 40, 'frame_num': 81, 'max_area': 1280.0 * 720.0}
    source = {'manifest': prepared / 'manifest.json', 'sha256': digest,
              'roots': {'checkpoint': checkpoint, 'prepared': prepared}}
    return compose.wan21_runtime(out, source=source, tokenizer=checkpoint / 'google/umt5-xxl/tokenizer.json',
                                 library=tmp_path / 'libwan21_native.so',
                                 cases={'r001': {'request': request, 'image': image}}, revision='rev')


def test_png_size_reads_the_header(tmp_path):
    png(tmp_path / 'a.png', 3, 2)
    assert compose.png_size(tmp_path / 'a.png') == (3, 2)
    (tmp_path / 'b.jpg').write_bytes(b'\xff\xd8' + bytes(30))
    with pytest.raises(ValueError, match='PNG'):
        compose.png_size(tmp_path / 'b.jpg')


def test_allocation_layout_matches_the_native_loader():
    assert compose.allocation_bytes([1, 1]) == 257
    assert compose.allocation_bytes([256, 256]) == 512
    assert compose.allocation_bytes([300, 10, 7]) == 512 + 256 + 7


def test_wan_geometry_follows_the_native_front_end():
    assert compose.wan_latent_size(720, 1280, 1280 * 720.0) == (90, 160)
    lat_h, lat_w = compose.wan_latent_size(480, 832, 1280 * 720.0)
    assert lat_h % 2 == 0 and lat_w % 2 == 0 and 8 * lat_h * 8 * lat_w <= 1280 * 720


def test_wan_composition_declares_actual_component_inventory(tmp_path):
    backend, runtime = compose_wan(tmp_path)
    components = runtime['components']
    assert components['t5'] == {'tensor_count': 2, 'payload_bytes': 310, 'allocation_bytes': 512 + 10}
    assert components['clip']['tensor_count'] == 1, 'only the visual tower is a Wan component'
    assert components['dit'] == {'tensor_count': 2, 'payload_bytes': 512, 'allocation_bytes': 512}
    case = runtime['cases']['r001']
    assert case['geometry'] == [720, 1280, 81]
    profile = json.loads(Path(case['profile_pin']['path']).read_text())
    assert profile['schema'] == 'wan21-resident-profile-v1' and profile['geometry'] == [720, 1280, 81]
    init = json.loads(Path(backend['initialization']['path']).read_text())
    assert init['op'] == 'init' and init['recipe_sha256'] == runtime['recipe_sha256']
    assert init['profiles'] == {'r001': case['profile_pin']} and init['options'] == {'world_size': 1}


def test_a_changed_backend_library_is_a_different_recipe(tmp_path):
    first = compose_wan(tmp_path / 'a')[1]['recipe_sha256']
    second = compose_wan(tmp_path / 'b', library=b'rebuilt')[1]['recipe_sha256']
    assert first != second


def test_wan_registration_plans_its_components_and_writes_native_requests(tmp_path):
    _, runtime = compose_wan(tmp_path)
    model = Wan21(runtime)
    plan = model._plan
    assert [c.name for c in plan.components] == ['t5', 'clip', 'vae', 'dit']
    assert set(model.windows) == {'wan21_vae', 'wan21_media'}
    assert model.model().recipe_sha256 == runtime['recipe_sha256']
    admitted = model.admit({'workflow': 'wan21', 'example': 'r001'}, lambda: None)
    try:
        request = json.loads(admitted.payload['path'].read_text())
        assert request['schema'] == 'wan21-request-v1' and request['image'] == runtime['cases']['r001']['image']
        assert admitted.payload['profile'] == 'r001'
    finally:
        model.dispose(admitted)
    with pytest.raises(ValueError, match='admitted example'):
        model.admit({'workflow': 'wan21', 'example': 'r001', 'prompt': 'other'}, lambda: None)


def ltx_inputs(tmp_path, world=1):
    weights = tmp_path / 'weights'
    tensors = {'text.a': 10, 'vae.a': 20, 'dit.model.diffusion_model.transformer_blocks.0.w': 30,
               'dit.model.diffusion_model.transformer_blocks.30.w': 40, 'upscale.a': 50}
    manifest = weights / 'native-checkpoint.json'
    digest = write(manifest, {'schema': 'native-checkpoint-v1',
                              'tensors': {k: {'bytes': v, 'dtype': 'BF16'} for k, v in tensors.items()}})
    declaration = weights / 'native-checkpoint.declaration.json'
    write(declaration, {'manifest': str(manifest), 'roots': {'weights': str(weights)}, 'sha256': digest})
    mount = tmp_path / 'vol'
    gold = mount / 'profiles/t2v/pipeline/run'
    write(gold / 'manifest.json', {'identity': {'request': {'height': 832, 'width': 1472, 'num_frames': 49,
                                                            'frame_rate': 24, 'prompt': 'p', 'seed': 42}}})
    write(mount / 'profiles/t2v/profile.json', {'inference': True, 'gold': str(gold), 'weights': '/elsewhere'})
    (tmp_path / 'libltx25_native.so').write_bytes(b'ltx')
    out = tmp_path / 'out'
    out.mkdir()
    return compose.ltx25_admission(out, mount=mount, weights=weights, declaration=declaration,
                                   library=tmp_path / 'libltx25_native.so', profiles=['t2v'], revision='rev',
                                   world=world)


def test_ltx_on_two_gpus_keeps_every_block_on_the_second(tmp_path):
    # Sequence parallel (models/ltx25/parallel.rs): GPU 0 the whole checkpoint, GPU 1 every transformer block.
    backend, admission = ltx_inputs(tmp_path, world=2)
    assert admission['weight_bytes_by_rank'] == [150, 70] and admission['device_weight_bytes'] == 150
    plan = LTX25(admission, world=2).preload_plan('t2v')
    assert [(c.name, c.priority) for c in plan.components] == [
        ('text_encoder', 0), ('dit', 1), ('video_vae', 2), ('spatial_upsampler', 3)]
    (second,) = plan.ranks[1:]
    assert [(c.name, c.priority, c.tensor_count, c.payload_bytes) for c in second] == [('dit', 1, 2, 70)]


def test_ltx_composition_and_registration(tmp_path):
    backend, admission = ltx_inputs(tmp_path)
    assert admission['weight_bytes_by_rank'] == [150] and admission['device_weight_bytes'] == 150
    profile = json.loads(Path(json.loads(Path(backend['initialization']['path']).read_text())['profiles']['t2v']['path']).read_text())
    assert profile['weights'] == str(tmp_path / 'weights'), 'weights come from the Volume the profile is served from'
    model = LTX25(admission)
    plan = model.preload_plan('t2v')
    assert [c.name for c in plan.components] == ['text_encoder', 'dit', 'video_vae', 'spatial_upsampler']
    assert model.windows['ltx_vae'].geometries == frozenset({(832, 1472, 49)})
    admitted = model.admit({'workflow': 'ltx25', 'example': 't2v'}, lambda: None)
    try:
        assert json.loads(admitted.payload['path'].read_text()) == {'height': 832, 'width': 1472, 'num_frames': 49,
                                                                   'frame_rate': 24, 'prompt': 'p', 'seed': 42}
    finally:
        model.dispose(admitted)


def test_backend_manifest_pins_the_runtime_libraries(tmp_path):
    (tmp_path / 'lib.so').write_bytes(b'x')
    (tmp_path / 'init.json').write_text('{}')
    definition = {'library': compose.pin(tmp_path / 'lib.so'), 'initialization': compose.pin(tmp_path / 'init.json')}
    pin = compose.manifest(tmp_path, {'wan21': definition}, {'cudnn': 92400})
    value = json.loads(Path(pin['path']).read_text())
    assert value['schema'] == 'native-backends-v1'
    assert value['backends']['wan21']['expected_versions'] == {'cudnn': 92400}


def owner_with(replies, pid=7):
    owner = SwitchOwner.__new__(SwitchOwner)
    owner.world_size, owner.identity, owner.retired = 1, None, False
    owner.process = SimpleNamespace(process=SimpleNamespace(pid=pid, poll=lambda: None), log_path='owner.log')
    owner.rpc = lambda command, checkpoint=lambda: None: replies.pop(0)
    return owner


def test_owner_identity_binds_the_started_process_and_its_gpu():
    info = dict(owner_pid=7, owner_instance='a', device_uuid='GPU-0', transaction_idle=True)
    owner = owner_with([dict(info), dict(info), dict(info, owner_instance='b')])
    owner.establish_identity()
    assert owner.identity['devices'] == [{'owner_pid': 7, 'owner_instance': 'a', 'device_uuid': 'GPU-0'}]
    owner.establish_identity()
    with pytest.raises(RuntimeError, match='lifetime changed'):
        owner.establish_identity()
    with pytest.raises(RuntimeError, match='primary GPU changed'):
        owner.verify_identity(dict(owner_pid=7, owner_instance='a', device_uuid='GPU-1'))


def test_owner_rejects_identity_from_another_process():
    owner = owner_with([dict(owner_pid=8, owner_instance='a', device_uuid='GPU-0')])
    with pytest.raises(RuntimeError, match='another process'):
        owner.establish_identity()


def test_h3_inventory_counts_every_file_backed_dit_tensor(tmp_path):
    from switching.h3 import dit_inventory, selections
    spec = lambda n: {'file': 'w.safetensors', 'bytes': n}
    write(tmp_path / 'dit/manifest.json', {'weights': {'a': spec(10), 'b': spec(20)}, 'buffers': {'c': spec(3)},
                                           'steps': [{'final_modulation': spec(4)}, {'final_modulation': spec(4)}],
                                           'final_modulation_plans': [{'steps': [spec(5)]}]})
    assert dit_inventory(tmp_path / 'dit') == (6, 46)
    config = {'models': {'dit': str(tmp_path / 'dit'), 'router': '/r', 'dense_library': '/d.so'}}
    value = selections({'fl2va': config})
    assert value['schema'] == 'h3-switch-selections-v1'
    assert value['selections']['fl2va'] == {
        'model': str(tmp_path / 'dit'), 'router': '/r', 'dense': '/d.so',
        'manifest_sha256': hashlib.sha256((tmp_path / 'dit/manifest.json').read_bytes()).hexdigest()}


def test_owner_pair_binds_both_ranks_and_their_gpus():
    rank = lambda pid, uuid: dict(owner_pid=pid, owner_instance=f'i{pid}', device_uuid=uuid)
    # The coordinator answers with rank 0's identity and every rank's row (h3-cp-coordinator.rs device-info).
    info = dict(rank(20, 'GPU-0'), transaction_idle=True, devices=[rank(20, 'GPU-0'), rank(21, 'GPU-1')])
    owner = owner_with([info, dict(info, devices=[rank(20, 'GPU-0'), rank(22, 'GPU-1')])])
    owner.world_size = 2
    owner.establish_identity()
    assert [row['device_uuid'] for row in owner.identity['devices']] == ['GPU-0', 'GPU-1']
    with pytest.raises(RuntimeError, match='rank lifetime or device changed'):
        owner.establish_identity()
    owner.verify_identity(dict(rank(20, 'GPU-0'), devices=[{'device_uuid': 'GPU-0'}, {'device_uuid': 'GPU-1'}]))
    with pytest.raises(RuntimeError, match='physical GPU set changed'):
        owner.verify_identity(dict(rank(20, 'GPU-0'), devices=[{'device_uuid': 'GPU-1'}, {'device_uuid': 'GPU-0'}]))
    with pytest.raises(ValueError, match='rank program'):
        SwitchOwner('/owner', '/nonexistent', {}, world_size=2)  # a pair needs its rank program


def test_h3_cp_rank_inventory_is_its_shards_and_every_constant(tmp_path):
    from switching.h3 import dit_inventory, selections
    spec = lambda n: {'file': 'w.safetensors', 'bytes': n}
    write(tmp_path / 'dit/manifest.json', {'weights': {'a': spec(10), 'b': spec(20)}, 'buffers': {'c': spec(3)},
                                           'steps': [{'final_modulation': spec(4)}], 'final_modulation_plans': []})
    shards = {'world_size': 2, 'groups': [{'ranks': [{'bytes': 8}, {'bytes': 8}]}, {'ranks': [{'bytes': 16}, {'bytes': 16}]}]}
    write(tmp_path / 'cp2/manifest.json', shards)
    digest = hashlib.sha256((tmp_path / 'cp2/manifest.json').read_bytes()).hexdigest()
    parallel = {'world': 2, 'shards': str(tmp_path / 'cp2'), 'manifest_sha256': digest, 'slices_sha256': 'e' * 64}
    # Two groups (one shard each) and two constants on every rank (AuroraV3 h3_preload_plan).
    assert dit_inventory(tmp_path / 'dit', parallel, 0) == dit_inventory(tmp_path / 'dit', parallel, 1) == (4, 31)
    with pytest.raises(RuntimeError, match='differs from its pin'):
        dit_inventory(tmp_path / 'dit', dict(parallel, manifest_sha256='0' * 64), 0)
    config = {'models': {'dit': str(tmp_path / 'dit'), 'router': '/r', 'dense_library': '/d.so'},
              'runtime': {'context_parallel': parallel}}
    assert selections({'fl2va': config})['selections']['fl2va']['shards'] == {
        'root': str(tmp_path / 'cp2'), 'manifest_sha256': digest, 'slices_sha256': 'e' * 64}


def test_the_shared_qwen_on_two_gpus_answers_for_both_ranks():
    from switching.h3 import ConditionerWeights
    devices = [{'device_uuid': 'GPU-0'}, {'device_uuid': 'GPU-1'}]
    reply = lambda op: dict(qwen_reply(op), device_uuid='GPU-0',
                            preload_inventory={'schema': 'native-preload-inventory-v1', 'components': [{'name': 'conditioner'}],
                                               'dispatch_order': ['conditioner']})
    owner = SimpleNamespace(invoke=lambda args: reply(args[0]))
    qwen = ConditionerWeights(SimpleNamespace(conditioner=lambda: owner), lambda: None, lambda: devices)
    value = qwen.prepare()
    assert value['all_ranks_completed'] is True and value['preload_inventory'] == reply('x')['preload_inventory']
    first, second = value['rank_receipts']
    assert first['device_uuid'] == 'GPU-0' and first['preload_inventory']['components'] == [{'name': 'conditioner'}]
    assert second == {'device_uuid': 'GPU-1', 'device_bytes_uploaded': 0, 'host_pinned_bytes': 0,
                      'preload_inventory': {'schema': 'native-preload-inventory-v1', 'components': [], 'dispatch_order': []}}
    assert qwen.prepare() is value  # the snapshot is captured once
    moved = ConditionerWeights(SimpleNamespace(conditioner=lambda: SimpleNamespace(
        invoke=lambda args: dict(reply(args[0]), device_uuid='GPU-1'))), lambda: None, lambda: devices)
    with pytest.raises(RuntimeError, match='another GPU'):
        moved.prepare()


def qwen_reply(operation, *, pid=11, released=100):
    return {'component': 'conditioner', 'model_load_count': 1, 'owner_pid': pid, 'owner_instance': 'q',
            'weight_transfer': {'operation': operation, 'model_files_reread': False, 'offloaded': operation == 'offload',
                                'host_pinned_bytes': 100, 'device_bytes_released': released if operation == 'offload' else 0}}


def test_the_shared_qwen_moves_only_by_framework_hooks():
    from switching.h3 import ConditionerWeights
    calls, loads = [], []

    class Owner:
        def invoke(self, args):
            calls.append(args[0])
            return qwen_reply(args[0])

    owner = Owner()
    shared = SimpleNamespace(conditioner=lambda: owner if loads else None)
    qwen = ConditionerWeights(shared, lambda: loads.append(1))
    assert qwen.loading() and qwen.device_reservation() == 0
    assert qwen.prepare()['weight_transfer']['operation'] == 'prepare-offload'
    assert loads == [1] and not qwen.loading() and qwen.host_pinned_bytes == 100
    qwen.prepare()  # the snapshot is captured once
    assert calls == ['prepare-offload']
    qwen.offload()
    assert qwen.offloaded and qwen.device_reservation() == 100
    assert qwen.offload() == {'already_offloaded': True, 'retained_host_bytes': 100}
    qwen.restore(lambda: None)
    assert calls == ['prepare-offload', 'offload', 'restore'] and not qwen.offloaded and qwen.device_reservation() == 0


def test_the_shared_qwen_rejects_another_process_or_unbounded_residency():
    from switching.h3 import QWEN_BYTES, ConditionerWeights
    replies = [qwen_reply('prepare-offload'), qwen_reply('offload', pid=12)]
    owner = SimpleNamespace(invoke=lambda args: replies.pop(0))
    qwen = ConditionerWeights(SimpleNamespace(conditioner=lambda: owner), lambda: None)
    qwen.prepare()
    with pytest.raises(RuntimeError, match='lifetime differs'):
        qwen.offload()
    replies[:] = [qwen_reply('offload', released=QWEN_BYTES + 1)]
    qwen.native_identity = None
    with pytest.raises(RuntimeError, match='device residency exceeds'):
        qwen.offload()


def test_identical_components_share_one_owner_and_its_preload(tmp_path):
    from switching.h3 import SharedComponents
    from core_infra.runtime.components import Component
    created = []
    shared = SharedComponents()
    shared.group = SimpleNamespace(owner=lambda *args, **kw: created.append(args) or object(), close=lambda: [])
    component = lambda name, *preload: Component(name, '/bin/true', preload)
    qwen = shared.owner(component('conditioner', 'preload', '/q'), {})
    assert shared.owner(component('conditioner', 'preload', '/q'), {}) is qwen and len(created) == 1
    assert shared.owner(component('video_encoder', 'preload-encoder', '/v', '-', '-'), {}) is not qwen
    assert shared.cached(component('conditioner', 'preload', '/q')) is None and shared.conditioner() is None
    shared.completed(component('conditioner', 'preload', '/q'), {'model_load_count': 1})
    assert shared.cached(component('conditioner', 'preload', '/q')) == {'model_load_count': 1}
    assert shared.cached(component('conditioner', 'preload', '/other')) is None
    assert shared.conditioner() is qwen
    assert shared.shares(component('video_decoder')) and not shared.shares(component('audio_vae'))
    shared.close()


def test_shared_models_require_identical_manifests(tmp_path):
    from switching.h3 import conditioner_inventory, share_models
    spec = lambda n, sha: {'bytes': n, 'sha256': sha}
    for workflow in ('fl2va', 'ref2va'):
        write(tmp_path / workflow / 'conditioner/model-manifest.json',
              {'weights': {'b': spec(300, 'b'), 'a': spec(10, 'a')}, 'buffers': {'c': spec(1, 'c')}})
        write(tmp_path / workflow / 'video_vae/manifest.json', {'weights': {'v': spec(4, 'v')}})
    configs = {w: {'models': {'conditioner': str(tmp_path / w / 'conditioner'), 'video_vae': str(tmp_path / w / 'video_vae'),
                              'audio_vae': str(tmp_path / w / 'audio_vae')}} for w in ('fl2va', 'ref2va')}
    shared = share_models(configs)
    assert shared['ref2va']['models']['conditioner'] == str(tmp_path / 'fl2va/conditioner')
    assert shared['ref2va']['models']['video_vae'] == str(tmp_path / 'fl2va/video_vae')
    assert shared['ref2va']['models']['audio_vae'] == str(tmp_path / 'ref2va/audio_vae')
    # name order a, b, c; each tensor 256-byte aligned: 10 -> 256 + 300 -> 556 -> 768 + 1
    assert conditioner_inventory(tmp_path / 'fl2va/conditioner')[:2] == (3, 769)
    write(tmp_path / 'ref2va/video_vae/manifest.json', {'weights': {'v': spec(4, 'other')}})
    with pytest.raises(ValueError, match='video_vae weights differ'):
        share_models(configs)
