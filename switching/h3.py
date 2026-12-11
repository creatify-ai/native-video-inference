"""Official H3 registration: FL2VA and Ref2VA as one H3 group, the DiT inside the shared owner.

As in AuroraV3 (creatify/deploy boreal_models.H3Models and on_demand_weights.Group), both
workflows run every identical component in one process: one Qwen conditioner and one video VAE
serve FL2VA and Ref2VA, so switching between them replaces only the DiT. Each workflow keeps its
own H3 session (models/minimax_h3_official/native_pipeline.py) for its request preparations and
audio VAE. The DiT is the switching owner itself, which loads FL2VA's or Ref2VA's DiT from its
pinned host cache (server.rs `backend h3`).

The framework moves the shared Qwen (boreal_models.H3ConditionerWeights): it captures a pinned
host snapshot at host warm, offloads Qwen when another model needs the GPU, and restores it
beside the DiT copy while the previous model decodes, or at the serial head.

On two GPUs the DiT is context parallel (h3-cp-coordinator.rs): each GPU keeps its half of the
selection's CP shards and the constants (buffers, final modulations) in its own pinned host cache.
Qwen and the VAEs stay on the first GPU, as in NVI's own two-GPU H3.
"""
import contextlib
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import threading

from core_infra.runtime import ProcessGroup
from core_infra.runtime.native_weights import (NativeModelProtocol, NativePreloadComponent, NativePreloadPlan,
                                               NativeWeightBackend, WeightRequirements)
from core_infra.runtime.resident_service import Admitted
from core_infra.runtime.weight_prefetch import DecodeWindowPolicy, ModelKey

GIB = 1 << 30
# The owner's DiT loader (H3_MODEL_LOAD_*): readers, chunk bytes, pinned slots, reader budget bytes.
READER_POLICY = (24, 32 << 20, 4, 1664 << 20)
# Declared bounds, measured sizes plus a margin. The framework charges them in full against its
# host budget, so all four switching models (H3, Wan, LTX) fit one 336 GiB container.
QWEN_BYTES = 52 * GIB  # the shared conditioner: 51.5 GB (48.0 GiB) on the GPU and as its pinned snapshot
DIT_HOST_BYTES = 84 * GIB  # FL2VA's and Ref2VA's DiT payloads together: 43.1 + 44.1 GB (81.2 GiB)
# Two GPUs: each rank's half of both selections' shards plus their constants (FL2VA 18.75 + 2.66,
# Ref2VA 18.75 + 3.54 GiB per rank: 87.4 GiB on both ranks).
CP2_DIT_HOST_BYTES = 90 * GIB
# One GPU's DiT bytes for a copy (weight_residency.rs DEVICE_BYTES / CP2_DEVICE_BYTES).
DIT_DEVICE_BYTES = {1: 48 * GIB, 2: 32 * GIB}
# Before H3's VAEs decode, the next model may copy into free memory beyond this reserve: H3's
# measured 768-square/portrait decoder arena peaks minus its persistent bytes are 8.5/10.0 GB.
DECODE_RESERVE = 18 * GIB
DECODE_GEOMETRIES = frozenset({(768, 768, 124), (768, 1376, 124), (1376, 768, 124)})
# Components FL2VA and Ref2VA run in one process each, when their programs and preloads match.
SHARED = frozenset({'conditioner', 'video_encoder', 'video_decoder'})
# The weights behind each shared model root, pinned by its manifest (every tensor's SHA-256).
SHARED_MODELS = (('conditioner', 'model-manifest.json'), ('video_vae', 'manifest.json'))


def dit_inventory(root, parallel=None, rank=0):
    """(tensor count, payload bytes) the owner uploads for one DiT (weight_residency.rs Selection::payload).
    With `parallel` (the config's context_parallel), one CP rank's: its shard of each group, counted
    as one tensor per group, and the constants every rank keeps (AuroraV3 h3_preload_plan)."""
    manifest = json.loads((Path(root) / 'manifest.json').read_bytes())
    constants = [*manifest['buffers'].values(), *(step['final_modulation'] for step in manifest['steps']),
                 *(spec for plan in manifest.get('final_modulation_plans', []) for spec in plan['steps'])]
    if parallel is None:
        specs = [*manifest['weights'].values(), *constants]
        return len(specs), sum(spec['bytes'] for spec in specs)
    raw = (Path(parallel['shards']) / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != parallel['manifest_sha256']:
        raise RuntimeError('H3 CP shard manifest differs from its pin')
    shards = json.loads(raw)
    if shards['world_size'] != parallel['world'] or not 0 <= rank < parallel['world']:
        raise ValueError('H3 CP shard topology differs from the declaration')
    physical = [group['ranks'][rank] for group in shards['groups']]
    return len(physical) + len(constants), sum(spec['bytes'] for spec in physical + constants)


def conditioner_inventory(root):
    """(tensor count, payload bytes, manifest SHA-256) of Qwen's snapshot (offload.rs HostWeights):
    its weights and buffers in name order, each 256-byte aligned (AuroraV3 h3_preload_plan)."""
    raw = (Path(root) / 'model-manifest.json').read_bytes()
    manifest = json.loads(raw)
    tensors = [spec for group in ('weights', 'buffers') for _, spec in sorted(manifest[group].items())]
    size = 0
    for spec in tensors:
        size = (size + 255) // 256 * 256 + spec['bytes']
    return len(tensors), size, hashlib.sha256(raw).hexdigest()


def reader_policy(component):
    """A component's cold reader policy from its declared loader environment (weight_loader.rs Config)."""
    environment = component.environment
    return (int(environment['H3_MODEL_LOAD_WORKERS']), int(environment['H3_MODEL_LOAD_CHUNK_MIB']) << 20,
            int(environment['H3_MODEL_LOAD_PINNED_SLOTS']), int(environment['H3_MODEL_LOAD_BUDGET_MIB']) << 20)


def selections(configs):
    """The owner's H3_SWITCH_SELECTIONS for {workflow: pipeline config}; a context-parallel config
    adds its CP package."""
    value = {}
    for workflow, config in configs.items():
        models = config['models']
        manifest = Path(models['dit']) / 'manifest.json'
        value[workflow] = {'model': models['dit'], 'router': models['router'], 'dense': models['dense_library'],
                           'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
        parallel = config.get('runtime', {}).get('context_parallel')
        if parallel:
            value[workflow]['shards'] = {'root': parallel['shards'], 'manifest_sha256': parallel['manifest_sha256'],
                                         **({'slices_sha256': parallel['slices_sha256']} if parallel.get('slices_sha256') else {})}
    return {'schema': 'h3-switch-selections-v1', 'selections': value}


def share_models(configs):
    """Each workflow's config with its Qwen and video VAE roots replaced by the first workflow's,
    so their sessions start one owner for each. Identical manifests only: weights never change."""
    first = next(iter(configs.values()))['models']
    result = {}
    for workflow, config in configs.items():
        models = dict(config['models'])
        for name, manifest in SHARED_MODELS:
            if (hashlib.sha256((Path(models[name]) / manifest).read_bytes()).digest() !=
                    hashlib.sha256((Path(first[name]) / manifest).read_bytes()).digest()):
                raise ValueError(f'H3 {workflow} {name} weights differ from the shared component')
            models[name] = first[name]
        result[workflow] = dict(config, models=models)
    return result


class SharedComponents:
    """One owner per identical H3 component across sessions (on_demand_weights.Group.component_key):
    keyed by its program and preload command. A session that finds a component's report reuses it
    instead of preloading; the owners live until this registry closes, after every session."""

    def __init__(self, timeout=900):
        self.directory = tempfile.TemporaryDirectory(prefix='h3-shared-')
        self.root = Path(self.directory.name)
        self.group = ProcessGroup(workers=2)
        self.timeout = timeout
        self.lock = threading.Lock()
        self.owners, self.reports = {}, {}

    @staticmethod
    def key(component):
        return component.name, str(component.program), tuple(map(str, component.preload))

    def shares(self, component):
        return component.name in SHARED

    def owner(self, component, environment):
        key = self.key(component)
        with self.lock:
            if key not in self.owners:
                name = f'{len(self.owners)}-{component.name}'
                self.owners[key] = self.group.owner(component.program, self.root / (name + '.sock'), environment,
                    self.root / (name + '.log'), timeout=self.timeout, sha256=component.program_sha256)
            return self.owners[key]

    def cached(self, component):
        with self.lock:
            return self.reports.get(self.key(component))

    def completed(self, component, report):
        with self.lock:
            self.reports.setdefault(self.key(component), report)

    def conditioner(self):
        """The loaded Qwen owner, or None before one has loaded."""
        with self.lock:
            keys = [key for key in self.reports if key[0] == 'conditioner']
            if len(keys) > 1:
                raise RuntimeError('registered H3 requires one shared conditioner owner')
            return self.owners[keys[0]] if keys else None

    def close(self):
        try:
            return self.group.close()
        finally:
            self.directory.cleanup()


class ConditionerWeights:
    """The shared Qwen's transfer protocol; the framework decides when to use it
    (AuroraV3 boreal_models.H3ConditionerWeights)."""

    def __init__(self, shared, load, devices=lambda: ()):
        """`load()`: start the shared Qwen owner and load its weights when no session has.
        `devices()`: the owner's GPUs; on two, Qwen on the first is the only rank with weights."""
        self.shared, self.load, self.devices = shared, load, devices
        self.host_pinned_bytes = 0
        self.offloaded = False
        self.last_transfer = None
        self.restore_device_bytes = 0
        self.native_identity = None
        self.lock = threading.Lock()

    def prepare(self):
        """Qwen's pinned host snapshot, captured once; its receipt is Qwen's preload inventory."""
        with self.lock:
            if self.host_pinned_bytes:
                return self.last_transfer
            if self.shared.conditioner() is None:
                self.load()
            return self._transfer('prepare-offload')

    def _transfer(self, operation):
        owner = self.shared.conditioner()
        if owner is None:
            return None
        details = owner.invoke([operation])
        identity = (details.get('owner_pid'), details.get('owner_instance'))
        if (type(identity[0]) is not int or identity[0] <= 0 or type(identity[1]) is not str or not identity[1]
                or self.native_identity is not None and identity != self.native_identity):
            raise RuntimeError('conditioner native owner lifetime differs')
        self.native_identity = identity
        transfer = details.get('weight_transfer', {})
        if (details.get('component') != 'conditioner' or details.get('model_load_count') != 1
                or transfer.get('model_files_reread') is not False or transfer.get('operation') != operation
                or transfer.get('offloaded') is not (operation == 'offload')):
            raise RuntimeError('shared conditioner residency transfer failed: ' + str(details)[:2000])
        pinned = transfer.get('host_pinned_bytes')
        if type(pinned) is not int or not 0 <= pinned <= QWEN_BYTES:
            raise RuntimeError('shared conditioner host residency exceeds its declared bound')
        if operation == 'offload':
            released = transfer.get('device_bytes_released')
            if type(released) is not int or not 0 < released <= QWEN_BYTES:
                raise RuntimeError('shared conditioner device residency exceeds its declared bound')
            self.restore_device_bytes = released
        ranked = self._ranked(details)
        self.host_pinned_bytes, self.offloaded, self.last_transfer = pinned, operation == 'offload', ranked
        return ranked

    def _ranked(self, details):
        """On two GPUs the framework joins Qwen's receipt to the DiT's rank by rank: Qwen's on the
        first GPU, an empty inventory on the second, which keeps no conditioner."""
        devices = list(self.devices())
        if len(devices) < 2:
            return details
        if details.get('device_uuid') != devices[0]['device_uuid']:
            raise RuntimeError('the shared conditioner runs on another GPU than the first rank')
        empty = [dict(device_uuid=row['device_uuid'], device_bytes_uploaded=0, host_pinned_bytes=0,
                      preload_inventory=dict(schema='native-preload-inventory-v1', components=[], dispatch_order=[]))
                 for row in devices[1:]]
        return dict(details, rank_receipts=[details, *empty], all_ranks_completed=True)

    def offload(self):
        with self.lock:
            if self.offloaded:
                return {'already_offloaded': True, 'retained_host_bytes': self.host_pinned_bytes}
            return self._transfer('offload')

    def restore(self, checkpoint):
        checkpoint()
        with self.lock:
            return self._transfer('restore')

    def device_reservation(self):
        return self.restore_device_bytes if self.offloaded else 0

    def loading(self):
        """No Qwen has loaded: the first session's own startup loads it, not a copy."""
        return self.shared.conditioner() is None


class H3:
    workflows = ('fl2va', 'ref2va')
    counts_separately = True

    def __init__(self, configs, selection_pin, *, revision, world=1):
        """`configs`: {workflow: prepared pipeline config}; `selection_pin`: the owner's selections file."""
        from models.minimax_h3_official.native_pipeline import MiniMaxH3Pipeline
        from models.minimax_h3_official.runtime.startup import components
        if world not in (1, 2):
            raise ValueError('switching H3 runs on one GPU or a context-parallel pair')
        if any(bool(config.get('runtime', {}).get('context_parallel')) != (world == 2) for config in configs.values()):
            raise ValueError('a two-GPU H3 registers context-parallel configs, one GPU unsharded ones')
        if not configs or set(configs) - set(self.workflows):
            raise ValueError('H3 registers FL2VA and/or Ref2VA')
        configs = share_models(configs)
        self.configs, self.revision, self.world = configs, revision, world
        self.pipelines = {workflow: MiniMaxH3Pipeline(config) for workflow, config in configs.items()}
        declared = json.loads(Path(selection_pin['path']).read_bytes())['selections']
        if hashlib.sha256(Path(selection_pin['path']).read_bytes()).hexdigest() != selection_pin['sha256']:
            raise RuntimeError('H3 switch selections changed')
        self.recipes = {workflow: declared[workflow]['manifest_sha256'] for workflow in configs}
        first = next(iter(configs.values()))
        count, size, digest = conditioner_inventory(first['models']['conditioner'])
        qwen = next(c for c in components(first, ('conditioner',), False, Path(tempfile.gettempdir()))
                    if c.name == 'conditioner')
        conditioner = NativePreloadComponent('conditioner', 0, count, size, digest, reader_policy(qwen), ('encoder',))
        self.plans = {}
        for workflow, config in configs.items():
            parallel = config.get('runtime', {}).get('context_parallel')
            ranks = []
            for rank in range(world):
                count, size = dit_inventory(config['models']['dit'], parallel, rank)
                dit = NativePreloadComponent('dit', 1, count, size, self.recipes[workflow], READER_POLICY, ('dit',))
                ranks.append((conditioner, dit) if rank == 0 else (dit,))
            self.plans[workflow] = NativePreloadPlan(ranks[0], tuple(ranks[1:]))
        self.windows = {'h3_vae': DecodeWindowPolicy(DECODE_RESERVE, geometries=DECODE_GEOMETRIES)}
        self.sessions, self.stack = {}, contextlib.ExitStack()
        self.shared = SharedComponents(first.get('request_timeout_s', 900))
        self.owner = None
        self.conditioner = ConditionerWeights(self.shared, self._load_conditioner, lambda: (
            (self.owner.identity or {}).get('devices', ()) if self.owner is not None else ()))
        self.decoded = set()  # workflows whose session has completed a request: its decoders are resident
        self.kept = []  # each session's first request directory: its component logs live there until close
        self.session_lock = threading.Lock()

    def model(self, workflow):
        return ModelKey('h3', self.revision, self.recipes[workflow])

    def startup(self):
        return [Admitted({'workflow': workflow}, self.model(workflow), {'selection': workflow}) for workflow in self.configs]

    def _load_conditioner(self):
        """Host warm: start the shared Qwen owner and load it as a session's startup would."""
        from core_infra.runtime.components import ComponentStartup
        from models.minimax_h3_official.runtime.framework import owner_environment
        from models.minimax_h3_official.runtime.startup import components
        workflow = next(iter(self.configs))
        config = self.configs[workflow]
        root = Path(tempfile.mkdtemp(prefix='qwen-', dir=self.shared.root))
        environment = owner_environment(config, self.pipelines[workflow].environment(), root, root)
        component = next(c for c in components(config, ('conditioner',), False, root) if c.name == 'conditioner')
        component = replace(component, after=(), required_preparations=())
        startup = ComponentStartup(root, environment, (component,), timeout=self.shared.timeout,
                                   owner_factory=lambda c, env, group: self.shared.owner(c, env),
                                   cached=self.shared.cached, completed=lambda name, report: self.shared.completed(component, report))
        try:
            startup.start()
            startup.ready('conditioner')
        finally:
            startup.close()

    def weights(self, owner, router):
        self.owner = owner
        qwen = self.conditioner
        return NativeWeightBackend.standard(
            owner, 'h3',
            protocol=NativeModelProtocol('h3-bounded-native-cache', self.world, ('conditioner', 'dit'),
                                         frozenset(self.windows), ('host_weights_ready',), True, component_preload=True),
            requirements=WeightRequirements(DIT_DEVICE_BYTES[self.world],
                                            pinned_host_bytes=DIT_HOST_BYTES if self.world == 1 else CP2_DIT_HOST_BYTES,
                                            gpu_prepare_required=True,
                                            auxiliary_pinned_host_bytes=QWEN_BYTES, auxiliary_device_bytes=QWEN_BYTES),
            requires_idle_workspace_release=True, reclaim_during_decode=True,
            on_activate=qwen.restore, on_evict=qwen.offload,
            auxiliary_host_residency=lambda: qwen.host_pinned_bytes,
            auxiliary_device_reservation=qwen.device_reservation,
            auxiliary_inventory=qwen.prepare, auxiliary_components=('conditioner',),
            prefetch_auxiliary=lambda: qwen.restore(lambda: None), auxiliary_loading=qwen.loading,
            preload_plan=lambda ticket: self.plans[router.lookup(ticket).payload['selection']],
            payload=lambda ticket: {'selection': router.lookup(ticket).payload['selection'],
                                    'recipe_sha256': ticket.model.recipe_sha256})

    def admit(self, request, checkpoint):
        request = dict(request)
        workflow = request.pop('workflow', 'fl2va')
        if workflow not in self.configs:
            raise ValueError('H3 workflow is not registered: ' + str(workflow))
        allowed = {'prompt', 'width', 'height', 'num_frames', 'seed', 'first_png', 'last_png',
                   'reference_descriptor', 'attention_backend', 'num_inference_steps'}
        if set(request) - allowed:
            raise ValueError('unported H3 request parameters: ' + ', '.join(sorted(set(request) - allowed)))
        checkpoint()
        return Admitted(dict(request, workflow=workflow), self.model(workflow), {'selection': workflow})

    def dispose(self, admitted):
        pass

    def session(self, workflow):
        """The workflow's resident H3 session, its DiT borrowed from the owner (created at first use)."""
        with self.session_lock:
            if workflow not in self.sessions:
                session = self.stack.enter_context(
                    self.pipelines[workflow].session(borrowed={'dit': self.owner.process}, shared=self.shared))
                self.sessions[workflow] = session
            return self.sessions[workflow]

    async def generate(self, item, router, checkpoint, cancellation, handoff):
        return await router.owned(lambda: self._generate(item, router, checkpoint), cancellation)

    def _generate(self, item, router, checkpoint):
        request = dict(item['admitted'].request)
        workflow = request.pop('workflow')
        starting = workflow not in self.sessions
        session = self.session(workflow)
        checkpoint()
        directory = Path(tempfile.mkdtemp(prefix=f'switch-h3-{workflow}-'))
        output = directory / 'output'
        frames = request['num_frames'] + (22 - request['num_frames'] % 17) % 17
        geometry = (request['height'], request['width'], frames)
        stop, failures, pollers = threading.Event(), [], []

        def poll():
            # The framework advances a window copy only when polled (Wan and LTX poll in their
            # request loops): Qwen's restore completes first, then the DiT copy is submitted.
            while not stop.wait(.005):
                try:
                    router.poll()
                except BaseException as error:
                    failures.append(error)
                    return

        def transformer_done(reply):
            # The DiT is done: the next model may load beside H3's VAE decode (reserve DECODE_RESERVE).
            # DECODE_RESERVE covers a resident decoder's working memory; a session's first request
            # still loads its decoders, so the next model waits for that request to finish.
            if workflow in self.decoded:
                router.window('h3_vae', geometry=geometry)
                pollers.append(threading.Thread(target=poll, name='h3-window-poll', daemon=True))
                pollers[0].start()
        try:
            report = session.run(request, output, after_transformer=transformer_done)
            marker = json.loads((output / 'dit' / 'report.json').read_bytes()).get('first_dit_start')
            video = (output / 'output.mp4').read_bytes()
            self.decoded.add(workflow)
        finally:
            stop.set()
            for poller in pollers:
                poller.join()
            if starting:
                self.kept.append(directory)
            else:
                shutil.rmtree(directory, ignore_errors=True)
        if failures:
            raise failures[0]
        return dict(video=video, bytes=len(video), video_sha256=hashlib.sha256(video).hexdigest(), native=report,
                    request=dict(item['admitted'].request), timing={'first_dit_start': marker})

    def close(self):
        try:
            self.stack.close()
        finally:
            try:
                self.shared.close()
            finally:
                self.sessions.clear()
                self.decoded.clear()
                for directory in self.kept:
                    shutil.rmtree(directory, ignore_errors=True)
                self.kept.clear()
