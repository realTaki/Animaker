"""Topology report for every triangle mesh in an exported GLB.

    python base/qa/mesh_report.py MODEL.glb [--check]

Reads the file back, so it tests what a viewer will load and not the arrays the
exporter was given. Vertices at the same position are welded first, because
exporters repeat them at colour-map seams. Counts zero-area triangles, open,
over-shared and wrongly turned edges, folds sharper than 170 degrees and strict
self crossings (see triangle-crossings.md for what those do not cover).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posed_glb import PosedGLB  # noqa: E402
from posed_glb import node_matrix as _local  # noqa: E402,F401  (researches/Q10/e3 imports it from here)
from strict_crossing_gate import exact  # noqa: E402

GATES = ('zeroArea', 'openEdges', 'overSharedEdges', 'wronglyTurnedEdges', 'folds', 'selfCrossings')


def mesh_report(points, triangles):
    points, triangles = np.asarray(points, float), np.asarray(triangles, int).reshape(-1, 3)
    points, weld = np.unique(points, axis=0, return_inverse=True)
    t = weld.reshape(-1)[triangles]
    p = points[t]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    longest = np.linalg.norm(p - np.roll(p, 1, 1), axis=2).max(1)
    double = np.linalg.norm(normal, axis=1)
    zero = double <= 1e-7 * np.maximum(longest, 1e-30) ** 2
    unit = normal / np.maximum(double, 1e-30)[:, None]
    edges = {}
    for i, f in enumerate(t):
        for a, b in zip(f, (f[1], f[2], f[0])):
            edges.setdefault((min(a, b), max(a, b)), []).append((a < b, i))
    pairs = [e for e in edges.values() if len(e) == 2]
    return {'vertices': len(points), 'triangles': len(t), 'zeroArea': int(zero.sum()),
            'openEdges': sum(len(e) == 1 for e in edges.values()), 'overSharedEdges': sum(len(e) > 2 for e in edges.values()),
            'wronglyTurnedEdges': sum(bool(a[0] == b[0]) for a, b in pairs),
            'folds': sum(bool(unit[a[1]] @ unit[b[1]] < np.cos(np.radians(170))) for a, b in pairs if not zero[a[1]] and not zero[b[1]]),
            'selfCrossings': len(exact(points, t, np.ones(len(t), bool))),
            'volume': float(np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)}


def is_clean(report):
    return report['volume'] > 0 and not any(report[k] for k in GATES)


def read_glb(path, world=True):
    """Name -> (points, triangles) for each mesh node, placed as a viewer shows the file at rest (see posed_glb.py).

    world=False returns the raw mesh-local positions.
    """
    model = PosedGLB(path)
    if world:
        return {p.name: (p.points, p.triangles) for p in model.parts()}
    out = {}
    for n in model.shown:
        node = model.nodes[n]
        for k, part in enumerate(model.doc['meshes'][node['mesh']]['primitives'] if 'mesh' in node else ()):
            v = model.array(part['attributes']['POSITION']).astype(float)
            i = model.array(part['indices']).astype(int).reshape(-1, 3) if 'indices' in part else np.arange(len(v)).reshape(-1, 3)
            out[f'{model.label[n]}/{k}'] = (v, i)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('glb', type=Path)
    ap.add_argument('--check', action='store_true', help='exit 1 unless every mesh is closed, outward and clean')
    args = ap.parse_args()
    reports = {name: mesh_report(*mesh) for name, mesh in read_glb(args.glb).items()}
    print(json.dumps(reports, indent=1))
    sys.exit(1 if args.check and not (reports and all(map(is_clean, reports.values()))) else 0)
