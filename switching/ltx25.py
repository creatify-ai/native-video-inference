"""LTX 2.5 registration: native backend `ltx25` inside the shared owner.

`admission` comes from compose.ltx25_admission: the checkpoint declaration, the per-rank device
bytes of its tensors, the recipe identity the backend was initialized with, and the admitted
profiles with their capture requests.
"""
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

from core_infra.runtime.native_weights import (NativeModelProtocol, NativePreloadComponent, NativePreloadPlan,
                                               NativeWeightBackend, WeightRequirements)
from core_infra.runtime.resident_service import Admitted
from core_infra.runtime.weight_prefetch import DecodeWindowPolicy, ModelKey

GIB = 1 << 30
PRELOAD_IDS = ('text_encoder', 'video_vae', 'dit', 'spatial_upsampler')
PREFIXES = ('text.', 'vae.', 'dit.', 'upscale.')
READER_POLICY = (24, 32 << 20, 4, 1664 << 20)  # readers, chunk bytes, pinned slots, reader budget bytes


def checkpoint_preload_components(checkpoint, world=1, rank=0):
    """{component: (tensor count, payload bytes)} of the weights `rank` keeps on its GPU."""
    if world not in (1, 2) or rank not in range(world):
        raise ValueError('LTX preload topology differs')
    raw = Path(checkpoint['manifest']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checkpoint['sha256']:
        raise RuntimeError('LTX preload checkpoint declaration SHA differs')
    manifest = json.loads(raw)
    if manifest.get('schema') != 'native-checkpoint-v1' or not isinstance(manifest.get('tensors'), dict):
        raise ValueError('LTX preload requires the admitted checkpoint tensor inventory')
    out = {}
    for name, prefix in zip(PRELOAD_IDS, PREFIXES):
        if rank and name != 'dit':
            continue

        def keep(key):
            # Two GPUs run the DiT sequence parallel (models/ltx25/parallel.rs): the first GPU keeps
            # the whole checkpoint, the second every transformer block (peer_partition).
            match = re.match(r'dit\.model\.diffusion_model\.transformer_blocks\.(\d+)\.', key)
            return not rank or bool(match and int(match[1]) < 48)
        tensors = [value for key, value in manifest['tensors'].items()
                   if key.startswith(prefix) and value.get('dtype') in ('BF16', 'F32') and keep(key)]
        if not tensors or any(type(value.get('bytes')) is not int or value['bytes'] <= 0 for value in tensors):
            raise ValueError('LTX preload component inventory is missing: ' + name)
        out[name] = (len(tensors), sum(value['bytes'] for value in tensors))
    return out


class LTX25:
    workflows = ('ltx25',)
    counts_separately = True
    windows = {'ltx_tail': DecodeWindowPolicy(4 * GIB, unavailable_families=frozenset({'ltx25'}))}

    def __init__(self, admission, world=1):
        sizes, checkpoint = admission.get('weight_bytes_by_rank'), admission.get('checkpoint')
        if (type(sizes) is not list or len(sizes) != world or any(type(n) is not int or n <= 0 for n in sizes)
                or admission.get('device_weight_bytes') != max(sizes) or not isinstance(checkpoint, dict)
                or not checkpoint.get('manifest') or len(checkpoint.get('sha256', '')) != 64 or not checkpoint.get('roots')):
            raise ValueError('LTX requires an admitted framework checkpoint and actual per-rank weight inventory')
        self.admission, self.world, self.warmed = admission, world, False
        self._rank_inventory = tuple(checkpoint_preload_components(checkpoint, world, rank) for rank in range(world))
        if [sum(size for _, size in inventory.values()) for inventory in self._rank_inventory] != sizes:
            raise ValueError('LTX admitted device bytes differ from its preload tensor inventory')
        geometries = frozenset((p['request']['height'], p['request']['width'], p['request']['num_frames'])
                               for p in admission['profiles'].values())
        self.windows = {**self.windows, 'ltx_vae': DecodeWindowPolicy(
            0, geometries=geometries, unavailable_families=frozenset({'ltx25'}), reclaimed_weights_only=True)}

    def model(self):
        return ModelKey('ltx25', self.admission['revision'], self.admission['recipe_sha256'])

    def startup(self):
        return [Admitted({'workflow': 'ltx25'}, self.model(), {'profile': name}) for name in self.admission['profiles']]

    def weights(self, owner, router):
        return NativeWeightBackend.standard(
            owner, 'ltx25',
            protocol=NativeModelProtocol('core_infra::model_load', self.world, PRELOAD_IDS, frozenset(self.windows),
                                         ('startup_loader',), 'core_infra::model_load', component_preload=True),
            requirements=WeightRequirements(self.admission['device_weight_bytes'],
                                            pinned_host_bytes=(112 * GIB if self.world == 2 else 71114917404),
                                            cold_headroom_bytes=3 * GIB, warm_headroom_bytes=512 << 20),
            warmed=lambda: self.warmed, requires_idle_workspace_release=True, requires_idle_auxiliary_release=True,
            preload_plan=lambda ticket: self.preload_plan(router.lookup(ticket).payload['profile']),
            payload=lambda ticket: {'profile': router.lookup(ticket).payload['profile']})

    def preload_plan(self, profile):
        i2v = bool(self.admission['profiles'][profile]['i2v'])
        # The copy order of the backend (models/ltx25/request.rs prefetch): on one GPU its declared
        # stages install the DiT before the VAE; on two GPUs an I2V copy loads the VAE encoder first.
        order = (('text_encoder', 'video_vae', 'dit', 'spatial_upsampler') if i2v and self.world == 2
                 else ('text_encoder', 'dit', 'video_vae', 'spatial_upsampler'))
        ranks = []
        for inventory in self._rank_inventory:
            components = []
            for priority, name in enumerate(order):
                if name not in inventory:
                    continue
                count, size = inventory[name]
                roles = {'text_encoder': ('encoder',), 'dit': ('dit',), 'spatial_upsampler': ('stage_bridge',),
                         'video_vae': ('encoder', 'decoder') if i2v else ('decoder',)}[name]
                components.append(NativePreloadComponent(name, priority, count, size,
                                                         self.admission['checkpoint']['sha256'], READER_POLICY, roles))
            ranks.append(tuple(components))
        return NativePreloadPlan(ranks[0], tuple(ranks[1:]))

    def admit(self, request, checkpoint):
        profile, directory, path, raw = self._admit_ltx(request)
        checkpoint()
        return Admitted(dict(request), self.model(), {'profile': profile, 'directory': directory, 'path': path, 'raw': raw})

    def _admit_ltx(self, request):
        allowed = {'workflow', 'profile', 'example', 'prompt', 'seed', 'height', 'width', 'num_frames',
                   'frame_rate', 'image_strength', 'image', 'return_video'}
        if set(request) - allowed:
            raise ValueError('unported LTX request parameters: ' + ', '.join(sorted(set(request) - allowed)))
        if 'example' in request and 'profile' in request:
            raise ValueError('select either an example or a profile')
        default = next(iter(self.admission['profiles']))
        profile = request.get('example', request.get('profile', default))
        if not isinstance(profile, str) or profile not in self.admission['profiles']:
            raise ValueError('select an admitted LTX profile')
        spec = self.admission['profiles'][profile]
        defaults = spec['request']
        raw = {key: defaults[key] for key in ('height', 'width', 'num_frames', 'frame_rate')}
        raw.update({key: request.get(key, defaults[key]) for key in ('prompt', 'seed')})
        if not isinstance(raw['prompt'], str) or not raw['prompt'] or len(raw['prompt'].encode()) > 16384:
            raise ValueError('LTX prompt must contain 1..16384 UTF-8 bytes')
        if type(raw['seed']) is not int or not 0 <= raw['seed'] < 1 << 64:
            raise ValueError('LTX seed must be an unsigned 64-bit integer')
        for key in ('height', 'width', 'num_frames', 'frame_rate', 'image_strength'):
            if key in request and (type(request[key]) is bool or request[key] != defaults.get(key)):
                raise ValueError('LTX ' + key + ' differs from the admitted profile')
        if 'image_strength' in defaults:
            raw['image_strength'] = defaults['image_strength']
        if 'return_video' in request and type(request['return_video']) is not bool:
            raise ValueError('return_video must be boolean')
        image = request.get('image', defaults.get('image') if 'example' in request else None)
        if bool(spec['i2v']) != (image is not None):
            raise ValueError('LTX image presence differs from the selected T2V/I2V profile')
        directory = Path(tempfile.mkdtemp(prefix='switch-ltx25-'))
        try:
            if image is not None:
                if isinstance(image, bytes):
                    blob = image
                elif isinstance(image, str) and image == defaults.get('image') and 'example' in request:
                    blob = Path(image).read_bytes()
                elif isinstance(image, str) and image.startswith('https://'):
                    from urllib.request import urlopen
                    with urlopen(image, timeout=30) as source:
                        blob = source.read((50 << 20) + 1)
                else:
                    raise ValueError('LTX image must be encoded bytes or an HTTPS URL')
                if not blob or len(blob) > 50 << 20:
                    raise ValueError('LTX image must contain 1..50 MiB')
                from PIL import Image
                with Image.open(io.BytesIO(blob)) as decoded:
                    if decoded.width * decoded.height > 64_000_000 or decoded.width < 1 or decoded.height < 1:
                        raise ValueError('LTX image dimensions are not admitted')
                    if (decoded.format != 'JPEG' or decoded.mode != 'RGB' or decoded.width < 2 or decoded.height < 2
                            or decoded.width % 2 or decoded.height % 2
                            or 'exif' in decoded.info or 'icc_profile' in decoded.info):
                        raise ValueError('LTX requires an even-sized RGB JPEG without EXIF/ICC metadata')
                    decoded.verify()
                path = directory / 'image.input'
                path.write_bytes(blob)
                raw['image'] = str(path)
            path = directory / 'request.json'
            path.write_text(json.dumps(raw, ensure_ascii=False))
            return profile, directory, path, raw
        except BaseException:
            shutil.rmtree(directory)
            raise

    def dispose(self, admitted):
        shutil.rmtree(admitted.payload['directory'], ignore_errors=True)

    async def generate(self, item, router, checkpoint, cancellation, handoff):
        return await router.owned(lambda: self._generate(item, router, checkpoint, handoff), cancellation)

    def _generate(self, item, router, checkpoint, handoff):
        owner, ticket, payload = router.native_owner, item['ticket'], item['admitted'].payload
        self.warmed = True
        output = payload['directory'] / 'output'

        def call(value):
            response = owner.rpc(['backend', 'ltx25', json.dumps(value)], checkpoint)
            owner.verify_identity(response)
            return response
        geometry = tuple(payload['raw'][key] for key in ('height', 'width', 'num_frames'))
        gate = router.decode_phase_gate(payload['directory'], 'ltx_vae', geometry=geometry, native_retirement=True)
        try:
            call(dict(op='start', profile=payload['profile'], request_id=ticket.request_id,
                      request=str(payload['path']), output=str(output),
                      prepared_generation=handoff['receipt']['generation'],
                      decode_phase_gate=gate.pin if gate is not None else None))
            while True:
                checkpoint()
                if gate is not None:
                    gate.poll()
                status = call(dict(op='status'))
                if status.get('failed'):
                    raise RuntimeError('LTX native inference failed: ' + str(status.get('error')))
                if status.get('phase') == 'decode_tail':
                    router.window('ltx_tail')
                router.poll()
                if status.get('result_ready'):
                    break
                time.sleep(.005)
        finally:
            if gate is not None:
                gate.close()
        report = call(dict(op='result', request_id=ticket.request_id))['report']
        if report.get('passed') is not True or report.get('forbidden_mapped_libraries'):
            raise RuntimeError('LTX native result failed or mapped a forbidden library')
        parallel = report.get('parallel', {})
        if (parallel.get('world_size') != self.world
                or {row['device_uuid'] for row in parallel.get('devices', [])}
                != {row['device_uuid'] for row in owner.identity['devices']}):
            raise RuntimeError('LTX must compute on the admitted physical GPU ensemble')
        video = (output / 'output.mp4').read_bytes()
        call(dict(op='ack', request_id=ticket.request_id))
        return dict(video=video, bytes=len(video), video_sha256=hashlib.sha256(video).hexdigest(),
                    request={**{k: v for k, v in payload['raw'].items() if k != 'image'},
                             'workflow': 'ltx25', 'profile': payload['profile']},
                    native=report, timing={'first_dit_start': report['first_dit_start']})
