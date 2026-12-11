"""CPU only: compose the hosted backends from prepared models.

Writes, under one directory, everything the owner and the registrations pin by SHA-256:

  backends.json         schema native-backends-v1: each backend's library and initialization
  wan21-init.json       the Wan backend's profiles and options
  wan21-<case>.json     one Wan profile per admitted case (wan21-resident-profile-v1)
  ltx25-init.json       the LTX backend's checkpoint declaration, profiles and options
  ltx25-<name>.json     each LTX profile, pointing at the weights of its Volume

and returns the registrations' specs (switching.wan21.Wan21 runtime, switching.ltx25.LTX25
admission). Every recipe identity covers the backend library, its profiles and the world size, so
a changed build or profile is a different model to the framework.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

from .ltx25 import checkpoint_preload_components

WAN_PREFIXES = (('t5', 't5.'), ('clip', 'clip.visual.'), ('vae', 'vae.'), ('dit', 'dit.'))


def sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def pin(path):
    return {'path': str(path), 'sha256': sha256(path)}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')
    return pin(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def allocation_bytes(sizes):
    """core_infra::weight_loader::tensor_allocation_layout: 256-byte aligned tensors, in order."""
    total = 0
    for size in sizes:
        total = ((total + 255) & ~255) + size
    return total


def png_size(path):
    """(width, height) from a PNG's IHDR chunk."""
    with Path(path).open('rb') as source:
        header = source.read(24)
    if header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        raise ValueError('Wan example images are PNG files')
    return struct.unpack('>II', header[16:24])


def wan_latent_size(height, width, max_area):
    """models/wan2.1/frontend.rs latent_size."""
    aspect = height / width

    def lat(value):
        return math.floor(math.floor(math.sqrt(value) / 8.0) / 2.0) * 2.0
    return round(lat(max_area * aspect)), round(lat(max_area / aspect))


def wan21_runtime(out, *, source, tokenizer, library, cases, revision, world=1):
    """`source`: the resident checkpoint declaration {manifest, sha256, roots} (models/wan2.1/prepare.py
    --resident-from); `tokenizer`: the published umt5 tokenizer.json;
    `cases`: {name: {'request': Wan request (frontend.rs Request), 'image': PNG path}}."""
    out = Path(out)
    manifest_path = Path(source['manifest'])
    if sha256(manifest_path) != source['sha256']:
        raise RuntimeError('Wan checkpoint manifest differs from its pin')
    manifest = json.loads(manifest_path.read_bytes())
    source = {'manifest': str(manifest_path), 'sha256': source['sha256'],
              'roots': {name: str(path) for name, path in source['roots'].items()}}
    components = {}
    for name, prefix in WAN_PREFIXES:
        sizes = [entry['bytes'] for key, entry in sorted(manifest['tensors'].items()) if key.startswith(prefix)]
        if not sizes:
            raise ValueError('Wan prepared checkpoint lacks component ' + name)
        components[name] = {'tensor_count': len(sizes), 'payload_bytes': sum(sizes), 'allocation_bytes': allocation_bytes(sizes)}
    tokenizer = pin(tokenizer)
    profiles, admitted = {}, {}
    for name, case in cases.items():
        image = Path(case['image'])
        width, height = png_size(image)
        request = case['request']
        lat_h, lat_w = wan_latent_size(height, width, request.get('max_area', 1280.0 * 720.0))
        geometry = [8 * lat_h, 8 * lat_w, request.get('frame_num', 81)]
        profile = write_json(out / f'wan21-{name}.json', {'schema': 'wan21-resident-profile-v1', 'checkpoint': source,
                                                          'tokenizer': tokenizer, 'geometry': geometry})
        profiles[name] = profile
        admitted[name] = {'profile': name, 'profile_pin': profile, 'geometry': geometry, 'request': request,
                          'image': pin(image), 'gold': case.get('gold')}
    recipe = digest({'library': sha256(library), 'profiles': profiles, 'world_size': world})
    init = write_json(out / 'wan21-init.json', {'op': 'init', 'recipe_sha256': recipe, 'profiles': profiles,
                                                'options': {'world_size': world}})
    runtime = {'revision': revision, 'recipe_sha256': recipe, 'checkpoint': source, 'components': components,
               'cases': admitted}
    return {'library': pin(library), 'initialization': init}, runtime


def ltx25_admission(out, *, mount, weights, declaration, library, profiles, revision, world=1):
    """`profiles`: names under MOUNT/profiles (examples/modal/ltx25.py prepare_profile)."""
    out = Path(out)
    declaration = json.loads(Path(declaration).read_bytes())
    checkpoint = {key: declaration[key] for key in ('manifest', 'sha256', 'roots')}
    pins, admitted = {}, {}
    for name in profiles:
        config = json.loads((Path(mount) / 'profiles' / name / 'profile.json').read_bytes())
        if config.get('inference') is not True:
            raise ValueError('LTX profile ' + name + ' is not an exported native profile')
        config['weights'] = str(weights)  # as examples/modal/ltx25.py infer: weights come from this Volume
        pins[name] = write_json(out / f'ltx25-{name}.json', config)
        request = json.loads((Path(config['gold']) / 'manifest.json').read_bytes())['identity']['request']
        i2v = 'image_sha256' in request or 'image' in request
        admitted[name] = {'i2v': i2v, 'request': {key: request[key] for key in
                          ('height', 'width', 'num_frames', 'frame_rate', 'prompt', 'seed') if key in request}}
    sizes = [sum(size for _, size in checkpoint_preload_components(checkpoint, world, rank).values())
             for rank in range(world)]
    recipe = digest({'library': sha256(library), 'profiles': pins, 'checkpoint': checkpoint['sha256'], 'world_size': world})
    init = write_json(out / 'ltx25-init.json', {'op': 'init', 'recipe_sha256': recipe, 'profiles': pins,
                                                'checkpoint': checkpoint, 'options': {'world_size': world}})
    admission = {'revision': revision, 'recipe_sha256': recipe, 'checkpoint': checkpoint,
                 'weight_bytes_by_rank': sizes, 'device_weight_bytes': max(sizes), 'profiles': admitted}
    return {'library': pin(library), 'initialization': init}, admission


def manifest(out, backends, expected_versions=None):
    """The owner's NATIVE_BACKENDS_MANIFEST; `expected_versions` pins the CUDA libraries each loads."""
    value = {'schema': 'native-backends-v1', 'backends': {}}
    for name, definition in backends.items():
        value['backends'][name] = dict(definition)
        if expected_versions:
            value['backends'][name]['expected_versions'] = expected_versions
    return write_json(Path(out) / 'backends.json', value)
