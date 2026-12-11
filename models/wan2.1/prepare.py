"""Prepare the published Wan 2.1 I2V-14B-720P checkpoint for native loading (CPU only, once).

    python models/wan2.1/prepare.py --checkpoint <published checkpoint> --out <prepared dir>

The published files are never modified. The prepared directory holds every weight serving reads,
in 64 MiB safetensors shards: a Modal Volume reads many files in parallel far faster than a few
large ones (about 10 GB/s against 5-6 GB/s for the published layout).

- `dit/`: the DiT's FP32 shards as BF16. Each tensor equals `tensor.to(torch.bfloat16)`, the dtype
  the official pipeline runs the DiT in.
- `t5/`, `clip/`, `vae/`: the published T5, CLIP and VAE `.pth` tensors, byte for byte.
- `derived.safetensors`: `freqs`, the float64 RoPE table that `WanModel.__init__` builds on the CPU.
- `manifest.json` (`native-checkpoint-v1`): every tensor's byte range, dtype, shape and SHA-256,
  under the prefixes `dit.`, `t5.`, `clip.` and `vae.`.
- `prepare-report.json`: the manifest's SHA-256. Serving pins this digest offline.

`freqs` needs PyTorch (CPU is enough) and safetensors; the BF16 conversion needs numpy. With
torch 2.13.0, safetensors 0.5.3 and glibc 2.39 (Ubuntu 24.04) the manifest matches
`REFERENCE_MANIFEST_SHA256`, the preparation behind the published parity results. The CPU
`torch.polar` uses glibc's cos/sin, so another glibc can change a few `freqs` entries by 1 ULP.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from core_infra.runtime.checkpoint import _select, build, convert, write  # noqa: E402

REPOSITORY = 'Wan-AI/Wan2.1-I2V-14B-720P'
REVISION = '8823af45fcc58a8aa999a54b04be9abc7d2aac98'
REFERENCE_MANIFEST_SHA256 = '0261458d7d20ca90ad744df2adddf89afa888566528e3db4d290573758bb5721'
DIT_SHARDS = 'diffusion_pytorch_model-*.safetensors'
# Published encoder files, by manifest tensor prefix; re-sharded unchanged.
COMPONENT_FILES = {
    't5.': 'models_t5_umt5-xxl-enc-bf16.pth',
    'clip.': 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth',
    'vae.': 'Wan2.1_VAE.pth',
}
SHARD_BYTES = 64 << 20
DIM, HEADS = 5120, 40  # WanModel's i2v-14B configuration


def rope_freqs():
    """`WanModel.freqs` as [1024, 64, 2] float64 (real, imaginary).

    `rope_params` is copied from `wan/modules/model.py` of Wan-Video/Wan2.1 at commit
    9737cba9c1c3c4d04b33fcad41c111989865d315 (Apache-2.0, Copyright 2024-2025 The Alibaba Wan
    Team Authors), so the table is computed by the same PyTorch CPU operations.
    """
    import torch

    def rope_params(max_seq_len, dim, theta=10000):
        assert dim % 2 == 0
        freqs = torch.outer(
            torch.arange(max_seq_len),
            1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)))
        return torch.polar(torch.ones_like(freqs), freqs)

    d = DIM // HEADS
    freqs = torch.cat([rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)),
                       rope_params(1024, 2 * (d // 6))], dim=1)
    return torch.view_as_real(freqs).contiguous()


def write_derived(path):
    from safetensors.torch import save_file
    save_file({'freqs': rope_freqs()}, str(path))


def prepare(checkpoint, out, workers=16):
    """Writes the prepared directory `out` for the published checkpoint directory `checkpoint`."""
    checkpoint, out = Path(checkpoint), Path(out)
    missing = [name for name in COMPONENT_FILES.values() if not (checkpoint / name).is_file()]
    shards = _select(checkpoint, [DIT_SHARDS]) if checkpoint.is_dir() else []
    if missing or not shards:
        raise FileNotFoundError(f'{checkpoint} is not the published {REPOSITORY} checkpoint '
                                f'(missing {missing or [DIT_SHARDS]})')
    out.mkdir(parents=True, exist_ok=True)
    report = {'checkpoint': {'repository': REPOSITORY, 'revision': REVISION, 'path': str(checkpoint)},
              'prepared': str(out), 'seconds': {}}
    began = time.time()
    report['convert'] = convert(checkpoint, shards, out / 'dit', shard_bytes=SHARD_BYTES, copy=['config.json'])
    for prefix, name in COMPONENT_FILES.items():
        report['convert_' + prefix[:-1]] = convert(checkpoint, [name], out / prefix[:-1], prefix=prefix[:-1],
                                                   shard_bytes=SHARD_BYTES, to_bf16=False)
    write_derived(out / 'derived.safetensors')
    report['seconds']['convert'] = round(time.time() - began, 1)
    hashed = time.time()
    roots = {'checkpoint': str(checkpoint), 'prepared': str(out)}
    files = [('prepared', f'dit/{name}', 'dit.') for name in _select(out / 'dit', ['*.safetensors'])]
    files.append(('prepared', 'derived.safetensors', 'dit.'))
    for prefix in COMPONENT_FILES:
        files += [('prepared', f'{prefix[:-1]}/{name}', prefix) for name in _select(out / prefix[:-1], ['*.safetensors'])]
    manifest = build(roots, files, workers=workers)
    digest = write(manifest, out / 'manifest.json')
    report['seconds']['manifest'] = round(time.time() - hashed, 1)
    report.update(manifest_sha256=digest, matches_reference=digest == REFERENCE_MANIFEST_SHA256,
                  tensors=len(manifest['tensors']),
                  bytes=sum(tensor['bytes'] for tensor in manifest['tensors'].values()))
    (out / 'prepare-report.json').write_text(json.dumps(report, indent=1) + '\n')
    return report


def f16_bits(raw, name=''):
    """fp32 little-endian bytes -> fp16 bytes, round to nearest even: core_infra's convert kernel
    (`__float2half_rn`), which converts the stored FP32 CLIP when the standalone server loads it."""
    import numpy as np
    values = np.frombuffer(raw, dtype='<f4')
    if np.isnan(values).any():
        raise ValueError(f'{name}: NaN in a weight to convert')
    with np.errstate(over='ignore'):  # out-of-range values become infinities, as on the GPU
        return values.astype('<f2').tobytes()


def resident_export(prepared, out, workers=16):
    """The prepared checkpoint as the resident backend keeps it (models/wan2.1/serving.rs).

    The resident session keeps every component in its runtime dtype in pinned host memory and
    restores it without conversion. The published CLIP is FP32 and runs in FP16, so its visual
    tower is written once in FP16 under `out/clip-f16/`; every other tensor keeps its prepared
    file. Returns the manifest's SHA-256; serve it with the roots checkpoint, prepared and resident.
    """
    prepared, out = Path(prepared), Path(out)
    source = json.loads((prepared / 'manifest.json').read_bytes())
    clip = {name: entry for name, entry in source['tensors'].items() if name.startswith('clip.visual.')}
    if not clip or any(entry['dtype'] != 'F32' for entry in clip.values()):
        raise ValueError('expected the prepared FP32 CLIP visual tower')
    shards, current, size = [], [], 0
    for name in sorted(clip):
        if current and size + clip[name]['bytes'] // 2 > SHARD_BYTES:
            shards.append(current)
            current, size = [], 0
        current.append(name)
        size += clip[name]['bytes'] // 2
    shards.append(current)
    directory = out / 'clip-f16'
    directory.mkdir(parents=True, exist_ok=True)
    roots = {'prepared': prepared}
    files = []
    for index, names in enumerate(shards):
        shard = f'clip-visual-{index + 1:05d}-of-{len(shards):05d}.safetensors'
        header, position = {}, 0
        for name in names:
            header[name] = {'dtype': 'F16', 'shape': clip[name]['shape'],
                            'data_offsets': [position, position + clip[name]['bytes'] // 2]}
            position += clip[name]['bytes'] // 2
        blob = json.dumps(header, separators=(',', ':')).encode()
        blob += b' ' * (-len(blob) % 8)
        temporary = directory / (shard + '.tmp')
        with temporary.open('wb') as stream:
            stream.write(struct.pack('<Q', len(blob)))
            stream.write(blob)
            for name in names:
                entry = clip[name]
                stored = source['files'][entry['file']]
                with (Path(roots[stored['root']]) / stored['path']).open('rb') as reader:
                    reader.seek(entry['offset'])
                    stream.write(f16_bits(reader.read(entry['bytes']), name))
        temporary.replace(directory / shard)
        files.append(('resident', f'clip-f16/{shard}', ''))
    converted = build({'resident': str(out)}, files, workers=workers)
    manifest = dict(source, files={**source['files'], **converted['files']},
                    tensors=dict(sorted({**source['tensors'], **converted['tensors']}.items())))
    if [k for k, v in manifest['tensors'].items() if k.startswith('clip.visual.') and v['dtype'] != 'F16']:
        raise RuntimeError('resident export left an FP32 CLIP visual tensor')
    return write(manifest, out / 'manifest.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--checkpoint', help=f'published {REPOSITORY} directory at {REVISION[:7]}')
    parser.add_argument('--out', required=True, help='prepared directory to write')
    parser.add_argument('--workers', type=int, default=16, help='hashing threads')
    parser.add_argument('--resident-from', metavar='PREPARED',
                        help='instead: export PREPARED for the resident backend (real-time switching) into --out')
    args = parser.parse_args(argv)
    if args.resident_from:
        print(json.dumps({'manifest_sha256': resident_export(args.resident_from, args.out, args.workers)}))
        return
    if not args.checkpoint:
        parser.error('--checkpoint is required')
    report = prepare(args.checkpoint, args.out, args.workers)
    print(json.dumps(report, indent=1))
    if not report['matches_reference']:
        print(f'note: manifest SHA-256 {report["manifest_sha256"]} differs from the reference preparation '
              f'{REFERENCE_MANIFEST_SHA256}; pin your own digest when serving', file=sys.stderr)


if __name__ == '__main__':
    main()
