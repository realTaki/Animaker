"""Read-only exact-input preflight for the original Q4/e8 replay; no inference or rendering."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parent

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('asset', 'gnm-root', 'mapper-root', 'identity', 'strict-gate', 'node-modules'):
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads((ROOT/'config.json').read_text())
    inputs = {
        'source_sha256': a.asset,
        'glr_sha256': a.gnm_root/'weights/glr_head_small.tflite',
        'glr_metadata_sha256': a.gnm_root/'weights/glr_metadata.json',
        'shape_sha256': a.gnm_root/'weights/gnm_head.npz',
        'mapper_sha256': a.mapper_root/'model.tflite',
        'mapper_metadata_sha256': a.mapper_root/'metadata.json',
        'identity_source_sha256': a.identity,
        'strict_gate_sha256': a.strict_gate,
    }
    for key, path in inputs.items():
        actual = sha(path)
        if actual != cfg[key]:
            raise ValueError(f'Original input digest mismatch: {key}')
        print(key, actual)
    for row in (ROOT/'final-source-lock.sha256').read_text().splitlines():
        expect, name = row.split()
        if sha(ROOT/name) != expect:
            raise ValueError(f'Final locked source differs: {name}')
    for path in (a.gnm_root/'upstream', a.gnm_root/'deps'):
        if not path.is_dir():
            raise ValueError(f'Missing pinned GNM cache subdirectory: {path.name}')
    if json.loads((a.node_modules/'three/package.json').read_text())['version'] != '0.179.1':
        raise ValueError('Original Three.js consumer version differs')
    print('Exact eight original external input digests, final locked source and native consumer verified.')

if __name__ == '__main__':
    main()
