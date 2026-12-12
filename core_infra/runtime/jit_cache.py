"""The driver's CUDA JIT cache, kept on a Volume once per driver and GPU.

Some library kernels reach the driver as PTX (cuDNN's runtime-compiled engines among them), and the
driver compiles them in every process whose compute cache lacks them. A fresh container starts with an
empty cache: on Modal's B200 driver 620.70.06 that compilation (about 200 MB of kernels) added 8-15 s
before Wan's first DiT step. The Modal examples therefore keep the cache on their Volume, one archive
per driver and GPU model:

    state = restore(root)   # before any model process starts: this host's archive, unpacked into a
                            # local directory; state['environment'] points the driver at it
    ...                     # requests
    save(state)             # on a writable Volume, after complete requests: archive the directory
                            # again if they added kernels

Without an archive for this host the directory starts empty and the driver fills it as usual, so a host
with a new driver costs one slow first request until a writable run saves its cache. A cold-start
sample calls save(state, first_only=True) once its clock has stopped: it writes only for a driver that
had no usable archive, so the first round of samples on a new driver records it for the next. The archive holds
only the driver's compiled output. Its SHA-256 is checked while it unpacks; a damaged archive is
discarded and the driver compiles again. An explicit CUDA_CACHE_PATH in the environment wins.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

MAXSIZE = 4 << 30  # the driver's own limit; its default, 256 MiB, barely holds one model's kernels


def host_key():
    """'<driver>-<gpu>' for this host's GPUs, for example '620.70.10-nvidia-b200'; None without
    nvidia-smi or with different GPU models or drivers."""
    try:
        listing = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = {tuple(field.strip() for field in line.split(',', 1)) for line in listing.splitlines() if line.strip()}
    if len(rows) != 1 or len(next(iter(rows))) != 2:
        return None
    driver, name = rows.pop()
    if not re.fullmatch(r'[0-9]+(\.[0-9]+)*', driver):
        return None
    return f"{driver}-{re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')}"


def restore(root, directory=None):
    """Unpack this host's archive from `root` into `directory` (a new temporary one by default).
    Returns the state for `save`: 'state' is restored, missing, rejected (SHA-256 mismatch), external
    (CUDA_CACHE_PATH already set) or no_gpu, and 'environment' holds the variables for the model's
    processes (none for external and no_gpu)."""
    started = time.monotonic()
    state = {'root': str(root), 'key': None, 'state': 'external', 'environment': {}}
    if os.environ.get('CUDA_CACHE_PATH'):
        return {**state, 'seconds': round(time.monotonic() - started, 3)}
    state['key'] = key = host_key()
    if key is None:
        return {**state, 'state': 'no_gpu', 'seconds': round(time.monotonic() - started, 3)}
    directory = Path(directory) if directory else Path(tempfile.mkdtemp(prefix='cuda-jit-cache-'))
    directory.mkdir(parents=True, exist_ok=True)
    state.update(directory=str(directory), state='missing', sha256=None,
                 environment={'CUDA_CACHE_PATH': str(directory), 'CUDA_CACHE_MAXSIZE': str(MAXSIZE)})
    pointer = Path(root, f'{key}.json')
    if pointer.is_file():
        record = json.loads(pointer.read_text())
        archive = Path(root, key, f"{record['sha256']}.tar")
        if archive.is_file():
            try:
                digest = unpack(archive, directory)
            except OSError:  # replaced by a concurrent save after this container's view was taken
                digest = None
            if digest == record['sha256']:
                state.update(state='restored', sha256=record['sha256'], bytes=archive.stat().st_size)
            else:
                shutil.rmtree(directory)
                directory.mkdir()
                state['state'] = 'rejected'
    state['files'] = listing(directory)
    state['seconds'] = round(time.monotonic() - started, 3)
    return state


def save(state, first_only=False):
    """Archive the cache directory under `state['root']` if requests added kernels since `restore` (or
    the last save); returns whether it wrote. The caller commits the Volume. The archive is named by its
    SHA-256 and written before the pointer file, so a container restoring meanwhile reads either the old
    archive or the new one, whole. With `first_only`, write only if `restore` found no usable archive
    for this host (missing or rejected): a cold-start sample then records a new driver's first archive,
    and ordinary runs add the rest."""
    if state.get('state') in ('external', 'no_gpu'):
        return False
    if first_only and state.get('state') not in ('missing', 'rejected'):
        return False
    directory, key = Path(state['directory']), state['key']
    files = listing(directory)
    if not files or files == state['files']:
        return False
    root = Path(state['root'])
    (root / key).mkdir(parents=True, exist_ok=True)
    partial = root / key / f'.partial-{os.getpid()}.tar'
    subprocess.run(['tar', '-C', str(directory), '-cf', str(partial), '.'], check=True)
    digest = sha256(partial)
    os.replace(partial, root / key / f'{digest}.tar')
    record = {'sha256': digest, 'bytes': (root / key / f'{digest}.tar').stat().st_size, 'files': len(files)}
    pointer = root / f'{key}.json'
    pointer.with_suffix('.partial').write_text(json.dumps(record, indent=1) + '\n')
    os.replace(pointer.with_suffix('.partial'), pointer)
    for old in (root / key).glob('*.tar'):
        if old.name != f'{digest}.tar':
            old.unlink(missing_ok=True)
    state.update(files=files, sha256=digest)
    return True


def report(state):
    """The state without the local paths and file list, for a request's or sample's details."""
    return {name: state[name] for name in ('state', 'key', 'sha256', 'bytes', 'seconds') if name in state}


def listing(directory):
    """{relative path: size} of every file under `directory`."""
    directory = Path(directory)
    return {str(path.relative_to(directory)): path.stat().st_size for path in sorted(directory.rglob('*')) if path.is_file()}


def unpack(archive, directory, chunk=16 << 20):
    """Extract `archive` into `directory` while hashing it; returns its SHA-256, or None if tar fails."""
    digest = hashlib.sha256()
    with open(archive, 'rb') as source, subprocess.Popen(['tar', '-x', '-C', str(directory)], stdin=subprocess.PIPE,
                                                         stderr=subprocess.DEVNULL) as tar:
        try:
            while block := source.read(chunk):
                digest.update(block)
                tar.stdin.write(block)
            tar.stdin.close()
        except BrokenPipeError:
            tar.kill()
            return None
        if tar.wait():
            return None
    return digest.hexdigest()


def sha256(path, chunk=16 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        while block := source.read(chunk):
            digest.update(block)
    return digest.hexdigest()
