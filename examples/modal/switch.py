"""Real-time model switching on Modal: official H3 (FL2VA and Ref2VA), Wan 2.1 and LTX 2.5 served
by one container, switching models from one request to the next.

    modal run examples/modal/switch.py --quick
    modal run examples/modal/switch.py --targets fl2va,wan21,ltx25 --gpus 2 --rounds 2

Run each model's own example once first, with the same Volume settings and --gpus: they prepare the
weights this example reads (`modal run examples/modal/h3.py`, `h3.py --workflow ref2va --reference
IMAGE`, `wan21.py` and `ltx25.py`, at its default 1472x832, 49 frames).

One native process per GPU set (the owner: H3's DiT server, hosting Wan's and LTX's native
backends) keeps every model's weights in host memory and computes every request.
core_infra/runtime/resident_service.py schedules the requests and moves the weights: while one
request decodes its video, the next request's model is copied to the GPU, so a switch costs about
as much as a request to the model already on the GPU. See switching/__init__.py.

The container first loads every target's weights into host memory (several minutes). It then runs
each target twice (warm-up), then per round, for each target in order: a switch from the previous
target, a baseline (the same model again) and a third request of that model, so that the
baseline's own decode overlaps no copy. Each request prints how long after its arrival its first
DiT step started, and each target the median extra time of a switch over its baseline.

--quick caps every request at 2 sampling steps: a fast check of the switching latency (the videos
are not usable). Without it each request runs its model's full steps (a Wan video takes about 7
minutes) and the last video of each model is saved under --out-dir. --rounds 0 runs the warm-up
only. Ref2VA's reference is --reference IMAGE, by default Wan's example image.

The first run does the one-time work: it builds the owner, H3's context-parallel coordinator and
Wan's backend library on the H3 example's image, and LTX's backend library on the LTX example's
image. It copies that library and the CUDA libraries it was built with (CUDA 13.2, cuBLAS 13.4,
cuDNN 9.24; every process of the container uses this one set) to the switching Volume, and writes
Wan's resident checkpoint there (CLIP's vision encoder in FP16, about 1 GB beside the prepared
weights it points to).

Settings: SWITCH_VOLUME (default nvi-switch), SWITCH_APP_NAME (default nvi-switch), and the
per-model examples' own: H3_VOLUME, H3_MOUNT, WAN21_VOLUME, LTX25_VOLUME, LTX25_MOUNT.
"""
import importlib.util
import json
import os
from pathlib import Path
import time

import modal

TARGETS = ('ltx25', 'wan21', 'fl2va', 'ref2va')
H3_TARGETS = ('fl2va', 'ref2va')
LTX_PROFILE = 't2v-1472x832x49'  # the LTX example's default geometry
SITE = '/usr/local/lib/python3.12/site-packages'
SOURCE = '/opt/native-video-inference'  # this checkout in the H3 image
OUT = '/opt/switch'  # the owner, the CP coordinator and Wan's backend library
LTX_LIBRARY = '/opt/switch-ltx/libltx25_native.so'
SHARED = '/switch'  # the switching Volume; exported paths are absolute, so keep it fixed
# The CUDA set every process uses (LTX's build), checked against each hosted backend's build.
VERSIONS = {'cuda_runtime': 13020, 'cublas_major': 13, 'cublas_minor': 4, 'cudnn': 92400}
# The owner as H3's DiT component (models/minimax_h3_official/runtime/startup.py): full SHA-256
# checks and a pinned host cache of the DiT weights.
H3_DIT_ENVIRONMENT = dict(
    H3_MODEL_LOAD_PIPELINE='1', H3_MODEL_LOAD_DIRECT_PINNED='1', H3_MODEL_LOAD_INIT_PREFETCH='1',
    H3_MODEL_LOAD_BALANCED_READERS='1', H3_MODEL_LOAD_SLAB='1', H3_MODEL_LOAD_WORKERS='24', H3_MODEL_LOAD_CHUNK_MIB='32',
    H3_MODEL_LOAD_PINNED_SLOTS='4', H3_MODEL_LOAD_BUDGET_MIB='1664', H3_MODEL_LOAD_WIDE_READERS='0',
    H3_MODEL_LOAD_LARGE_BUDGET='0', H3_DIT_LOAD_AUX_WITH_WEIGHTS='1', H3_DIT_HOST_CACHE='1', H3_DIT_HOST_CACHE_GIB='96',
    NATIVE_CORE_READ_LAZY_ZEROED='1', H3_CP_WORLD='1', H3_CP_RANK='0', H3_VIDEO_VAE_WORLD_SIZE='1')
REF2VA_PROMPT = 'The subject walks through a garden.'

VOLUME_NAME = os.environ.get('SWITCH_VOLUME', 'nvi-switch')
APP_NAME = os.environ.get('SWITCH_APP_NAME', 'nvi-switch')
shared = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


def load(name):
    """A sibling example (h3, wan21, ltx25) as a module, for its images and pins."""
    spec = importlib.util.spec_from_file_location(f'{name}_example', Path(__file__).with_name(f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_switch():
    """Image build step (CPU): the owner (H3's DiT server with hosted backends), H3's CP coordinator
    and Wan's backend library, from this checkout with the H3 image's SDK set."""
    import shutil
    import subprocess
    nvidia = Path(SITE) / 'nvidia'
    cuda = Path('/usr/local/cuda')
    blas, cudnn, frontend = nvidia / 'cu13', nvidia / 'cudnn', Path('/opt/cudnn-frontend')
    includes = [cuda / 'include', blas / 'include', cudnn / 'include', frontend / 'include',
                Path(SOURCE) / 'models/minimax_h3_official/kernels/common', *sorted(nvidia.glob('*/include'))]
    env = dict(os.environ, CUDA_HOME=str(cuda), H3_CUDA_ARCH='100a', WAN_CUDA_ARCH='100a',
               H3_SUBBLOCK_AOT_ROOT='/opt/h3-subblock', H3_CUBLAS_ROOT=str(blas), H3_CUDNN_ROOT=str(cudnn),
               H3_NCCL_ROOT=str(nvidia / 'nccl'), H3_CUDNN_FRONTEND=str(frontend),
               H3_TORCH_INCLUDE=f'{SITE}/torch/include', NATIVE_CORE_TORCH_INCLUDE=f'{SITE}/torch/include',
               H3_CUTLASS_ROOT='/opt/flashinfer-headers/flashinfer/data/cutlass',
               H3_VENDOR_INCLUDES=':'.join(map(str, includes)), CARGO_TARGET_DIR='/opt/switch-target',
               PATH=f"/root/.cargo/bin:/usr/local/cuda/bin:{os.environ['PATH']}")
    for command in (['cargo', 'build', '--locked', '--release', '-p', 'h3-official-native-run',
                     '--features', 'cuda,external-backends', '--bin', 'h3-official-model-run',
                     '--bin', 'h3-official-cp-coordinator'],
                    ['cargo', 'build', '--locked', '--release', '-p', 'wan21-native', '--features', 'cuda', '--lib']):
        subprocess.run(command, cwd=SOURCE, env=env, check=True)
    Path(OUT, 'bin').mkdir(parents=True, exist_ok=True)
    shutil.copy2('/opt/switch-target/release/h3-official-model-run', f'{OUT}/bin/h3-owner')
    shutil.copy2('/opt/switch-target/release/h3-official-cp-coordinator', f'{OUT}/bin/h3-cp-coordinator')
    shutil.copy2('/opt/switch-target/release/libwan21_native.so', f'{OUT}/libwan21_native.so')
    shutil.rmtree('/opt/switch-target')


def build_ltx_library():
    """Image build step (CPU): LTX's backend library, with the LTX image's SDKs."""
    import subprocess
    subprocess.run(f'cd {SOURCE} && CARGO_TARGET_DIR=/opt/ltx-target cargo build --locked --release -p ltx25-native'
                   f' --features backend --lib && install -D -m 0644 /opt/ltx-target/release/libltx25_native.so'
                   f' {LTX_LIBRARY} && rm -rf /opt/ltx-target', shell=True, check=True)


if modal.is_local():
    h3, wan, ltx = load('h3'), load('wan21'), load('ltx25')
    VOLUMES = {'h3': (h3.VOLUME_NAME, h3.MOUNT), 'wan21': (wan.VOLUME_NAME, wan.MOUNT), 'ltx25': (ltx.VOLUME_NAME, ltx.MOUNT)}
else:
    VOLUMES = json.loads(os.environ.get('SWITCH_MODEL_VOLUMES', '{}'))
# Containers import this file again; carry the local settings into them.
settings = {'SWITCH_VOLUME': VOLUME_NAME, 'SWITCH_APP_NAME': APP_NAME, 'SWITCH_MODEL_VOLUMES': json.dumps(VOLUMES)}
if modal.is_local():
    image = h3.image.run_function(build_switch, cpu=32, memory=65536, timeout=3 * 3600).env(settings)
    ltx_image = ltx.native.run_function(build_ltx_library, cpu=16, memory=32768, timeout=3600).env(settings)
else:
    image = ltx_image = modal.Image.debian_slim()
# Created when missing, as the per-model examples do: `missing` then names what to prepare.
models = {mount: modal.Volume.from_name(name, create_if_missing=True).read_only() for name, mount in VOLUMES.values()}


@app.function(image=modal.Image.debian_slim().env(settings), cpu=1, memory=1024, volumes=models)
def missing(targets: list, gpus: int, mounts: dict, wan_prepared: str, ltx_declaration: str) -> list:
    """What the per-model examples have not prepared yet, as the commands that prepare it."""
    flag = f' --gpus {gpus}' if gpus != 1 else ''
    commands = []
    for workflow in (t for t in targets if t in H3_TARGETS):
        config = Path(mounts['h3'], 'prepared', workflow, 'native.json' if gpus == 1 else f'native-cp{gpus}.json')
        if not config.is_file():
            reference = ' --reference IMAGE' if workflow == 'ref2va' else ''
            commands.append(f'modal run examples/modal/h3.py --workflow {workflow}{reference}{flag}')
    if 'wan21' in targets and not Path(wan_prepared, 'prepare-report.json').is_file():
        commands.append('modal run examples/modal/wan21.py')
    if 'ltx25' in targets and not (Path(ltx_declaration).is_file()
                                   and Path(mounts['ltx25'], 'profiles', LTX_PROFILE).is_dir()):
        commands.append('modal run examples/modal/ltx25.py')
    return commands


@app.function(image=ltx_image, cpu=8, memory=32768, timeout=1800, volumes={SHARED: shared})
def export_ltx() -> dict:
    """Once per LTX build: its backend library and the CUDA libraries it was built with."""
    import hashlib
    import shutil
    library = Path(LTX_LIBRARY)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    root = Path(SHARED) / ('ltx-' + digest[:12])
    if (root / 'export.json').exists():
        return json.loads((root / 'export.json').read_bytes())
    # Written under a private name, then renamed: runs started together may export at once.
    stage = root.with_name(f'.{root.name}-{os.getpid()}-{time.time_ns()}')
    (stage / 'runtime').mkdir(parents=True)
    shutil.copy2(library, stage / library.name)
    keep = ('libcudart.so', 'libcublas.so', 'libcublasLt.so', 'libnvrtc.so', 'libnvrtc-builtins', 'libnvJitLink.so')
    for path in (Path(SITE) / 'nvidia/cu13/lib').iterdir():
        if path.name.startswith(keep):
            shutil.copy2(path, stage / 'runtime' / path.name, follow_symlinks=False)
    for directory, name in ((Path(SITE) / 'nvidia/cudnn/lib', 'cudnn'), (Path(SITE) / 'av.libs', 'av.libs'),
                            (Path(SITE) / 'pillow.libs', 'pillow.libs')):
        shutil.copytree(directory, stage / 'runtime' / name, symlinks=True)
    runtime = root / 'runtime'
    report = {'root': str(root), 'library': {'path': str(root / library.name), 'sha256': digest},
              'runtime': str(runtime), 'files': sorted(p.name for p in (stage / 'runtime').rglob('*') if p.is_file())}
    (stage / 'export.json').write_text(json.dumps(report, indent=1) + '\n')
    try:
        stage.rename(root)
    except OSError:  # another run exported this library first
        shutil.rmtree(stage)
    shared.commit()
    return json.loads((root / 'export.json').read_bytes())


@app.function(image=image, cpu=16, memory=32768, timeout=3600, volumes={**models, SHARED: shared})
def export_wan(wan_spec: dict) -> dict:
    """Once per Wan checkpoint: its resident checkpoint (models/wan2.1/prepare.py resident_export)."""
    import hashlib
    spec = importlib.util.spec_from_file_location('wan21_prepare', f'{SOURCE}/models/wan2.1/prepare.py')
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    out = Path(SHARED) / ('wan21-resident-' + wan_spec['manifest_sha256'][:12])
    manifest = out / 'manifest.json'
    if manifest.exists():
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    else:
        digest = prepare.resident_export(wan_spec['prepared'], out)
        shared.commit()
    return {'manifest': str(manifest), 'sha256': digest,
            'roots': {'checkpoint': wan_spec['checkpoint'], 'prepared': wan_spec['prepared'], 'resident': str(out)}}


def plan(targets, rounds):
    """Each target twice (every model has then served and decoded once), then per round, for each
    target: switch (from the previous target), baseline, and a third request of the same model."""
    sequence = [(target, 'warm-up') for _ in range(2) for target in targets]
    pairs = []
    for round_ in range(rounds):
        for target in targets:
            base = len(sequence)
            sequence += [(target, 'switch'), (target, 'baseline'), (target, 'repeat')]
            pairs.append(dict(target=target, source=sequence[base - 1][0], round=round_, switch=base, baseline=base + 1))
    return sequence, pairs


def signature(family, native):
    """The hashes of a request's raw outputs (not of its MP4)."""
    if family == 'wan21':
        return {'latent': native['latent_sha256'], 'video': native['video_raw_sha256']}
    if family in H3_TARGETS:
        return {name: entry.get('sha256') for name, entry in native['outputs'].items()}
    value = {Path(v['path']).name: v['sha256'] for v in native['outputs']}
    value['audio.f32.raw'] = native['decoded']['audio']['output']['sha256']
    value.update({Path(v['path']).name: v['sha256'] for v in native['decoded']['video']['outputs']})
    return value


def reference_descriptor(data, directory, longest_edge=1536):
    """Ref2VA's normalized image reference, as examples/modal/h3.py writes it."""
    import io
    from PIL import Image
    with Image.open(io.BytesIO(data)) as source:
        source = source.convert('RGB')
        scale = min(1.0, longest_edge / max(source.size))
        width, height = (max(32, int(side * scale) // 32 * 32) for side in source.size)
        raw = directory / 'reference.rgb'
        raw.write_bytes(source.resize((width, height), Image.Resampling.BICUBIC).tobytes())
    descriptor = directory / 'reference-image.json'
    descriptor.write_text(json.dumps({'schema': 'h3-ref2va-normalized-rgb-v1', 'references': [
        {'type': 'image', 'file': str(raw), 'width': width, 'height': height, 'has_audio': False}]}))
    return descriptor


@app.function(image=image, gpu='B200', cpu=16, memory=344064, timeout=4 * 3600, volumes={**models, SHARED: shared.read_only()})
def serve(targets: list, gpus: int, rounds: int, quick: bool, reference: bytes, h3_spec: dict, wan_spec: dict,
          wan_source: dict, ltx_spec: dict, ltx_export: dict) -> dict:
    import asyncio
    import hashlib
    import io
    import statistics
    import tempfile
    import traceback
    import urllib.request
    from PIL import Image
    from switching import compose
    from switching.service import make_service
    work = Path(tempfile.mkdtemp(prefix='switch-'))
    image = urllib.request.urlopen(wan_spec['image_url']).read()
    if hashlib.sha256(image).hexdigest() != wan_spec['image_sha256']:
        raise RuntimeError("Wan's example image differs from its pin")
    spec, backends, requests = {}, {}, {}
    if 'wan21' in targets:
        png = work / 'wan-example.png'
        Image.open(io.BytesIO(image)).convert('RGB').save(png, 'PNG')
        backends['wan21'], spec['wan21'] = compose.wan21_runtime(
            work, source=wan_source, tokenizer=f"{wan_spec['checkpoint']}/google/umt5-xxl/tokenizer.json",
            library=f'{OUT}/libwan21_native.so', cases={'wan21-r001': {'request': wan_spec['request'], 'image': png}},
            revision=wan_spec['revision'], world=gpus)
        requests['wan21'] = {'workflow': 'wan21', 'example': 'wan21-r001'}
    if 'ltx25' in targets:
        backends['ltx25'], spec['ltx25'] = compose.ltx25_admission(
            work, mount=ltx_spec['mount'], weights=ltx_spec['weights'], declaration=ltx_spec['declaration'],
            library=ltx_export['library']['path'], profiles=[LTX_PROFILE], revision=ltx_spec['revision'], world=gpus)
        requests['ltx25'] = {'workflow': 'ltx25', 'example': LTX_PROFILE}
    runtime = ltx_export['runtime']
    # Every process (the owner and H3's conditioner and VAE processes) resolves the one CUDA set.
    os.environ['LD_LIBRARY_PATH'] = ':'.join([runtime, f'{runtime}/cudnn', f'{SITE}/nvidia/nccl/lib', f'{runtime}/av.libs',
                                              f'{runtime}/pillow.libs', '/opt/h3-subblock',
                                              f'{SOURCE}/target/native/minimax_h3_official'])
    environment = dict(os.environ, NATIVE_FIRST_DIT_TRACE='1', LTX25_WORLD_SIZE=str(gpus),
                       LTX25_KERNEL_CACHE=f"{ltx_spec['mount']}/kernel-cache", CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if backends:
        registry = compose.manifest(work, backends, VERSIONS)
        environment.update(NATIVE_BACKENDS_MANIFEST=registry['path'], NATIVE_BACKENDS_MANIFEST_SHA256=registry['sha256'])
    h3_targets = [t for t in targets if t in H3_TARGETS]
    if h3_targets:
        from switching.h3 import selections
        configs = {}
        for workflow in h3_targets:
            name = 'native.json' if gpus == 1 else f'native-cp{gpus}.json'  # two GPUs: context parallel
            config = json.loads(Path(h3_spec['mount'], 'prepared', workflow, name).read_bytes())
            configs[workflow] = config.get('pipeline_config', config)
        request = dict(width=768, height=768, num_frames=124, seed=0, attention_backend='subblock_sparse_attn')
        requests['fl2va'] = dict(request, workflow='fl2va', prompt=h3_spec['prompt'])
        requests['ref2va'] = dict(request, workflow='ref2va', prompt=REF2VA_PROMPT,
                                  reference_descriptor=str(reference_descriptor(reference or image, work)))
        pin = compose.write_json(work / 'h3-selections.json', selections(configs))
        environment.update(H3_DIT_ENVIRONMENT, H3_SWITCH_SELECTIONS=pin['path'], H3_SWITCH_SELECTIONS_SHA256=pin['sha256'])
        spec['h3'] = dict(configs=configs, selection_pin=pin, revision=h3_spec['revision'])
    if quick:
        environment['NATIVE_SWITCH_BENCH_STEPS'] = '2'
    # Two GPUs: H3's CP coordinator starts the owner on each GPU (switching/owner.py).
    owner = f'{OUT}/bin/h3-owner'
    service = make_service(spec, program=owner if gpus == 1 else f'{OUT}/bin/h3-cp-coordinator',
                           directory=work / 'owner', environment=environment,
                           host_budget_bytes=(330 if gpus == 1 else 332) << 30, world_size=gpus,
                           rank_program=owner if gpus == 2 else None)
    sequence, pairs = plan(targets, rounds)
    report = dict(targets=targets, gpus=gpus, quick=quick, sequence=sequence, records=[], videos={}, passed=False)
    tasks = []

    async def run():
        began = time.monotonic()
        await service.preload_models()
        report['host_load_seconds'] = time.monotonic() - began
        print(f"every model's weights in host memory after {report['host_load_seconds']:.0f} s", flush=True)

        async def one(index):
            family, kind = sequence[index]
            reply = await service.generate_async(dict(requests[family]))
            timing = reply['timing']
            record = dict(index=index, family=family, kind=kind, first_dit_ms=timing['first_dit_seconds'] * 1000,
                          copied_bytes=timing['weight_handoff']['receipt'].get('device_bytes_uploaded') or 0,
                          video_sha256=reply['video_sha256'], signature=signature(family, reply['native']))
            print(f"{index:3d}  {family:6s}  {kind:8s}  first DiT step {record['first_dit_ms']:8.0f} ms after arrival"
                  f"  {record['copied_bytes'] / 1e9:6.1f} GB copied to the GPU", flush=True)
            if not quick:
                report['videos'][family] = reply['video']
            return record
        # Two requests in flight: the service knows the next model while the current one decodes.
        tasks.append(asyncio.create_task(one(0)))
        while service.active is None and not tasks[0].done():
            await asyncio.sleep(.002)
        if len(sequence) > 1:
            tasks.append(asyncio.create_task(one(1)))
        for index in range(len(sequence)):
            await tasks[index]
            if index + 2 < len(sequence):
                tasks.append(asyncio.create_task(one(index + 2)))
        records = report['records'] = [task.result() for task in tasks]
        report['stable_outputs'] = {family: len({json.dumps(r['signature'], sort_keys=True) for r in records
                                                 if r['family'] == family}) == 1 for family in targets}
        report['comparisons'] = [dict(pair, switch_ms=records[pair['switch']]['first_dit_ms'],
                                      baseline_ms=records[pair['baseline']]['first_dit_ms'],
                                      baseline_copied_bytes=records[pair['baseline']]['copied_bytes'])
                                 for pair in pairs]
        for row in report['comparisons']:
            row['additional_ms'] = row['switch_ms'] - row['baseline_ms']
        report['p50_additional_ms'] = {t: statistics.median(c['additional_ms'] for c in report['comparisons']
                                                            if c['target'] == t) for t in targets if pairs}
        report['passed'] = (all(report['stable_outputs'].values())
                            and all(c['baseline_copied_bytes'] == 0 for c in report['comparisons']))

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(run())
    except BaseException as error:  # noqa: BLE001 - reported with the requests that finished
        report.update(error=repr(error)[-4000:], traceback=traceback.format_exc()[-8000:])
        report['records'] = [t.result() for t in tasks if t.done() and not t.cancelled() and t.exception() is None]
        log = work / 'owner' / 'owner.log'
        report['owner_log_tail'] = log.read_text(errors='replace')[-12000:] if log.exists() else None
    finally:
        try:
            loop.run_until_complete(service.aclose())
        finally:
            loop.close()
    return report


@app.local_entrypoint()
def main(targets: str = ','.join(TARGETS), gpus: int = 1, rounds: int = 1, quick: bool = False, reference: str = '',
         out_dir: str = 'switch-outputs'):
    """Serve the targets' requests in order from one container. --quick: 2 sampling steps per request."""
    chosen = targets.split(',')
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(TARGETS):
        raise SystemExit(f'--targets: distinct names from {",".join(TARGETS)}')
    if gpus not in (1, 2) or rounds < 0:
        raise SystemExit('--gpus must be 1 or 2 and --rounds at least 0')
    h3_spec = dict(mount=h3.MOUNT, revision=h3.REVISION, prompt=h3.PROMPT)
    wan_spec = dict(prepared=wan.PREPARED, manifest_sha256=wan.MANIFEST_SHA256, checkpoint=wan.CHECKPOINT,
                    image_url=wan.EXAMPLE_IMAGE, image_sha256=wan.EXAMPLE_IMAGE_SHA256, request=wan.request_spec(),
                    revision=wan.REVISION)
    ltx_spec = dict(mount=ltx.MOUNT, weights=ltx.WEIGHTS_DIR, declaration=ltx.DECLARATION, revision=ltx.MODEL_REVISION)
    commands = missing.remote(chosen, gpus, {model: mount for model, (_, mount) in VOLUMES.items()},
                              wan.PREPARED, ltx.DECLARATION)
    if commands:
        raise SystemExit('Prepare these models first, with the same Volume settings:\n  ' + '\n  '.join(commands))
    ltx_export = export_ltx.remote()
    wan_source = export_wan.remote(wan_spec) if 'wan21' in chosen else None
    runner = serve.with_options(gpu='B200:2', cpu=32) if gpus == 2 else serve
    report = runner.remote(chosen, gpus, rounds, quick, Path(reference).read_bytes() if reference else b'',
                           h3_spec, wan_spec, wan_source, ltx_spec, ltx_export)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for family, video in report.pop('videos').items():
        (out / f'{family}.mp4').write_bytes(video)
        print(f'video   {out / f"{family}.mp4"}')
    path = out / time.strftime('report-%Y%m%dT%H%M%S.json')
    path.write_text(json.dumps(report, indent=1) + '\n')
    if report.get('error'):
        print(report.get('owner_log_tail') or '')
        raise SystemExit(f"failed: {report['error']} (report {path})")
    for target, value in report['p50_additional_ms'].items():
        print(f'{target:6s}  a switch adds {value:+.0f} ms to the first DiT step (median over {rounds} rounds)')
    print('outputs identical across repeats' if all(report['stable_outputs'].values())
          else f"outputs differ across repeats: {report['stable_outputs']}")
    print(f'report  {path}')
