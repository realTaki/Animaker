"""Validate the pinned experiment inputs before a new private replay."""
from pathlib import Path
import argparse
import hashlib

HERE = Path(__file__).resolve().parent


def verify_inputs(external, barbara, lumine, qa):
    aliases = {
        'inputs/barbara/private-geometry-arrays.json': barbara,
        'inputs/barbara/private-component-receipt.json': barbara.parent / 'private-component-receipt.json',
        'inputs/lumine/private-inspection-arrays.json': lumine,
        'qa/strict_crossing_gate.py': qa / 'strict_crossing_gate.py',
    }
    checked = []
    for line in (HERE / 'prereg.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = aliases.get(name)
        if path is None:
            path = external / name.removeprefix('external/') if name.startswith('external/') else HERE / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Pinned input missing or different: {name}')
        checked.append(name)
    return checked


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('external', 'barbara', 'lumine', 'qa'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()
    print(f'Verified {len(verify_inputs(a.external, a.barbara, a.lumine, a.qa))} exact preregistration inputs.')
