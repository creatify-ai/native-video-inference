"""Official Wan 2.1 registration: native backend `wan21` inside the shared owner.

`runtime` comes from compose.wan21_runtime: the checkpoint identity, the per-component tensor
inventory of the prepared checkpoint, the recipe identity the backend was initialized with, and
the admitted cases (profile, geometry, request, image).
"""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

from core_infra.runtime.native_weights import (NativeModelProtocol, NativePreloadComponent, NativePreloadPlan,
                                               NativeWeightBackend, WeightRequirements)
from core_infra.runtime.resident_service import Admitted
from core_infra.runtime.weight_prefetch import DecodeWindowPolicy, ModelKey

GIB = 1 << 30
COMPONENTS = ('t5', 'clip', 'vae', 'dit')
POLICY = (24, 32 << 20, 4, 1664 << 20)  # readers, chunk bytes, pinned slots, reader budget bytes


class Wan21:
    workflows = ('wan21', 'wan2.1')
    counts_separately = True

    def __init__(self, runtime, world=1):
        if world not in (1, 2):
            raise ValueError('Wan requires one or two physical GPUs')
        self.runtime, self.world, self.warmed = runtime, world, False
        inventory = runtime['components']
        if set(inventory) != set(COMPONENTS):
            raise ValueError('Wan component declaration is incomplete')
        components = tuple(NativePreloadComponent(
            name, 1 if name == 'dit' else 0, inventory[name]['tensor_count'], inventory[name]['payload_bytes'],
            runtime['checkpoint']['sha256'], POLICY,
            ('encoder', 'decoder') if name == 'vae' else (('dit',) if name == 'dit' else ('encoder',)))
            for name in COMPONENTS)
        self._plan = NativePreloadPlan(components, ((components[-1],),) if world == 2 else ())
        geometries = frozenset(tuple(case['geometry']) for case in runtime['cases'].values())
        # Before the VAE allocates: the next model may use the bytes of Wan's retired DiT/T5/CLIP.
        # During the CPU-side MP4 encoding: the GPU work of this request is complete.
        self.windows = {
            'wan21_vae': DecodeWindowPolicy(0, geometries=geometries, unavailable_families=frozenset({'wan21'}),
                                            reclaimed_weights_only=True),
            'wan21_media': DecodeWindowPolicy(0, geometries=geometries, unavailable_families=frozenset({'wan21'}),
                                              source_gpu_complete=True)}

    def model(self):
        return ModelKey('wan21', self.runtime['revision'], self.runtime['recipe_sha256'])

    def startup(self):
        return [Admitted({'workflow': 'wan21', 'example': name}, self.model(), {'profile': self.runtime['cases'][name]['profile']})
                for name in self.runtime['cases']]

    def weights(self, owner, router):
        return NativeWeightBackend.standard(
            owner, 'wan21',
            protocol=NativeModelProtocol('core_infra::model_load', self.world, COMPONENTS, frozenset(self.windows),
                                         ('host_weights_ready',), True, component_preload=True),
            requirements=WeightRequirements(sum(part['allocation_bytes'] for part in self.runtime['components'].values()),
                                            pinned_host_bytes=self.host_bytes(), cold_headroom_bytes=2 * GIB,
                                            warm_headroom_bytes=512 << 20),
            warmed=lambda: self.warmed, requires_idle_workspace_release=True, requires_idle_auxiliary_release=True,
            reclaim_during_decode=True, preload_plan=lambda ticket: self._plan,
            payload=lambda ticket: {'profile': router.lookup(ticket).payload['profile']})

    def host_bytes(self):
        """Pinned RAM bound: every component on the first GPU and, on two, the DiT again for the
        second (CFG parallel), each rank with 2 GiB of slack (measured: 42.8 GiB on one GPU)."""
        parts = self.runtime['components']
        size = sum(part['allocation_bytes'] for part in parts.values())
        if self.world == 2:
            size += parts['dit']['allocation_bytes']
        return -(-size // GIB) * GIB + 2 * self.world * GIB

    def admit(self, request, checkpoint):
        if set(request) - {'workflow', 'example'}:
            raise ValueError('Wan requests name an admitted example')
        name = request.get('example')
        if name not in self.runtime['cases']:
            raise ValueError('unknown admitted official Wan example')
        case = self.runtime['cases'][name]
        directory = Path(tempfile.mkdtemp(prefix='switch-wan21-'))
        try:
            image = Path(case['image']['path'])
            if hashlib.sha256(image.read_bytes()).hexdigest() != case['image']['sha256']:
                raise RuntimeError('official Wan example image changed')
            path = directory / 'request.json'
            path.write_text(json.dumps(dict(schema='wan21-request-v1', request=case['request'], image=case['image']),
                                       sort_keys=True) + '\n')
            checkpoint()
            return Admitted(dict(request, workflow='wan21'), self.model(),
                            dict(profile=case['profile'], path=path, directory=directory, case=case))
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def dispose(self, admitted):
        shutil.rmtree(admitted.payload['directory'], ignore_errors=True)

    async def generate(self, item, router, checkpoint, cancellation, handoff):
        return await router.owned(lambda: self._generate(item, router, checkpoint, handoff), cancellation)

    def _generate(self, item, router, checkpoint, handoff):
        owner, ticket = router.native_owner, item['ticket']
        payload = item['admitted'].payload
        case, output = payload['case'], payload['directory'] / 'output'
        self.warmed = True

        def call(value):
            response = owner.rpc(['backend', 'wan21', json.dumps(value)], checkpoint)
            owner.verify_identity(response)
            return response
        gate = router.decode_phase_gate(payload['directory'], 'wan21_vae', geometry=tuple(case['geometry']),
                                        native_retirement=True)
        try:
            if self.runtime.get('full_gold_observation'):
                request = payload['path']
                call(dict(op='verify', request_id=ticket.request_id, decode_phase_gate=gate.pin if gate else None,
                          config=dict(profile=case['profile_pin'],
                                      request=dict(path=str(request), sha256=hashlib.sha256(request.read_bytes()).hexdigest()),
                                      gold=case['gold'], output=str(output))))
            else:
                call(dict(op='start', profile=payload['profile'], request_id=ticket.request_id,
                          request=str(payload['path']), output=str(output),
                          decode_phase_gate=gate.pin if gate else None))
            while True:
                checkpoint()
                if gate:
                    gate.poll()
                status = call(dict(op='status'))
                if status.get('failed'):
                    raise RuntimeError('Wan native inference failed: ' + str(status.get('error')))
                if status.get('phase') == 'decode_tail':
                    router.window('wan21_media', geometry=tuple(case['geometry']))
                router.poll()
                if status.get('result_ready'):
                    break
                time.sleep(.005)
        finally:
            if gate:
                gate.close()
        report = call(dict(op='result', request_id=ticket.request_id))['report']
        video = (output / 'output.mp4').read_bytes()
        call(dict(op='ack', request_id=ticket.request_id))
        return dict(video=video, bytes=len(video), video_sha256=hashlib.sha256(video).hexdigest(), native=report,
                    request={**item['admitted'].request, 'height': report['height'], 'width': report['width'],
                             'num_frames': report['frames']},
                    timing={'first_dit_start': report['first_dit_start']})
