"""One ResidentModelService over the registered models, all computing in one owner process."""
import json
import threading

from core_infra.runtime.resident_service import ResidentModelService

from .owner import SwitchOwner

GIB = 1 << 30


class Shell:
    """The service under the registrations: it serves no workflow of its own.

    It owns the native owner's lifetime: closing the service stops the owner process."""

    def __init__(self, request_timeout=3600, world_size=1):
        self.closed = threading.Event()
        self.request_timeout, self.world_size = request_timeout, world_size
        self.on_resident_failure = self.factory = None
        self.broken = False
        self.owners = []
        self.adapters = []

    def health(self):
        return json.dumps({'status': 'ok', 'requests_served': 0, 'workflows': [], 'capabilities': {}})

    async def aclose(self):
        self.closed.set()
        try:
            for adapter in self.adapters:  # model sessions borrow the owner: close them first
                if hasattr(adapter, 'close'):
                    adapter.close()
        finally:
            for owner in self.owners:
                owner.retire()


def make_service(spec, *, program, directory, environment, program_sha256=None, request_timeout=3600,
                 host_budget_bytes=224 * GIB, only=None, world_size=1, rank_program=None):
    """`spec`: {'h3': H3 arguments, 'wan21': Wan21 runtime, 'ltx25': LTX25 admission} from compose;
    `only` limits the models. On two GPUs `program` is H3's CP coordinator and `rank_program` the
    owner it starts on each GPU (SwitchOwner)."""
    from .h3 import H3
    from .ltx25 import LTX25
    from .wan21 import Wan21
    registrations = {'h3': lambda value: H3(**value, world=world_size),
                     'wan21': lambda value: Wan21(value, world=world_size),
                     'ltx25': lambda value: LTX25(value, world=world_size)}
    selected = [name for name in registrations if name in spec and (only is None or name in only)]
    if not selected:
        raise ValueError('register at least one model')
    shell = Shell(request_timeout, world_size)
    adapters = [registrations[name](spec[name]) for name in selected]
    shell.adapters = adapters

    def owner(base, checkpoint):
        checkpoint()
        value = SwitchOwner(program, directory, environment, sha256=program_sha256, world_size=world_size,
                            rank_program=rank_program)
        base.owners.append(value)
        return value
    return ResidentModelService(shell, adapters, owner_factory=owner, host_budget_bytes=host_budget_bytes)
