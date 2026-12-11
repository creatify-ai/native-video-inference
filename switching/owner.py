"""The native owner process: every registered model computes inside it.

The framework (core_infra.runtime.resident_service) drives the owner through a small protocol:
`rpc` sends one command (`device-info`, `backend FAMILY JSON`, `backend-select FAMILY JSON`),
`establish_identity`/`verify_identity` prove that every reply came from the same process on the
same GPU, and `retire` stops the process after a failure. A new owner starts from nothing.
"""
import json
from pathlib import Path
import time
import uuid

from core_infra.runtime import ProcessGroup
from core_infra.runtime.native_control import NativeControlClient

IDENTITY_KEYS = ('owner_pid', 'owner_instance', 'device_uuid')


class SwitchOwner:
    """H3's DiT server, started once, hosting the registered native backends.

    `program` is the DiT server built with the `external-backends` feature; `environment` carries
    NATIVE_BACKENDS_MANIFEST(_SHA256), the pinned manifest of the hosted backends.

    On two GPUs (as AuroraV3's dual owner) `program` is H3's CP coordinator: it starts `rank_program`
    (that DiT server) once per GPU and routes each command (h3-cp-coordinator.rs): H3's own to both
    ranks, every hosted backend's to rank 0, whose process drives Wan's and LTX's second GPU.
    """

    def __init__(self, program, directory, environment, *, sha256=None, world_size=1, timeout=3600,
                 rank_program=None):
        if world_size not in (1, 2) or (world_size == 2) != (rank_program is not None):
            raise ValueError('the switching owner runs on one GPU, or as a CP pair with its rank program')
        self.world_size = world_size
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.socket_paths = {'dit': self.directory / 'dit.sock'}
        self.identity = None
        self.router = None
        self.retired = False
        if world_size == 2:
            environment = dict(environment, H3_CP_WORLD='2', H3_CP_RANK_PROGRAM=str(rank_program),
                               H3_CP_RANK_LOG_DIR=str(self.directory))
        self.group = ProcessGroup(workers=2)
        try:
            self.process = self.group.owner(program, self.socket_paths['dit'], environment,
                                            self.directory / 'owner.log', timeout=timeout, sha256=sha256)
        except BaseException:
            self.group.close()
            raise

    @property
    def log_path(self):
        return self.process.log_path

    def observe(self):
        if self.retired or self.process.process.poll() is not None:
            raise RuntimeError('native owner exited; see ' + str(self.log_path))

    def rpc(self, command, checkpoint=lambda: None):
        path = self.directory / ('rpc-' + uuid.uuid4().hex + '.json')

        def waiting():
            checkpoint()
            self.observe()
        # The first command can arrive before the owner has bound its socket.
        client = NativeControlClient(self.socket_paths['dit'], [str(part) for part in command], path,
                                     connect_timeout=600, checkpoint=waiting)
        try:
            while client.poll() is None:
                waiting()
                time.sleep(.005)
            response = json.loads(path.read_bytes())
            if response.get('ok') is not True:
                raise RuntimeError('native owner command failed: ' + str(response)[:2000]
                                   + '; see ' + str(self.log_path))
            return response['details']
        finally:
            client.close()
            path.unlink(missing_ok=True)

    def verify_identity(self, value):
        if self.identity is None:
            raise RuntimeError('native owner identity missing')
        for key in ('owner_pid', 'owner_instance'):
            if value.get(key) != self.identity[key]:
                raise RuntimeError('native owner lifetime changed: ' + key)
        if 'device_uuid' in value and value['device_uuid'] != self.identity['device_uuid']:
            raise RuntimeError('native primary GPU changed')
        if value.get('devices'):
            actual = tuple(row['device_uuid'] for row in value['devices'])
            if actual != tuple(row['device_uuid'] for row in self.identity['devices']):
                raise RuntimeError('native physical GPU set changed')

    def establish_identity(self, checkpoint=lambda: None):
        value = self.rpc(['device-info'], checkpoint)
        devices = value.get('devices', [value])
        if self.identity is None:
            if len(devices) != self.world_size or len({row['device_uuid'] for row in devices}) != self.world_size:
                raise RuntimeError('native owner device topology differs')
            # On two GPUs rank 0 answers for the coordinator this group started.
            if self.world_size == 1 and value['owner_pid'] != self.process.process.pid:
                raise RuntimeError('device-info came from another process than the started owner')
            self.identity = {key: value[key] for key in IDENTITY_KEYS}
            self.identity['devices'] = [{key: row[key] for key in IDENTITY_KEYS} for row in devices]
        else:
            self.verify_identity(value)
            if (len(devices) != len(self.identity['devices']) or any(
                    any(actual.get(key) != expected[key] for key in IDENTITY_KEYS)
                    for actual, expected in zip(devices, self.identity['devices']))):
                raise RuntimeError('native rank lifetime or device changed')
        return value

    def attach(self, router):
        self.router = router

    def release_idle_workspaces(self, checkpoint):
        """Before another model's weights load: free what idle registered models keep on the GPU.

        The hosted backends release their own workspaces when they evict; H3 registers its idle
        layouts and decoder pools here once it is a switchable model."""
        checkpoint()
        self.last_workspace_release = {}
        return self.last_workspace_release

    def retire(self):
        self.retired = True
        return self.group.close()

    close = retire
