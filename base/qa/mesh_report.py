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
from strict_crossing_gate import exact  # noqa: E402
from topology_gate import GLB  # noqa: E402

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


def _local(node):
    if 'matrix' in node:
        return np.array(node['matrix'], float).reshape(4, 4).T
    x, y, z, w = np.array(node.get('rotation', (0, 0, 0, 1)), float)
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn * np.array(node.get('scale', (1, 1, 1))), node.get('translation', (0, 0, 0))
    return m


def read_glb(path, world=True):
    """Name -> (points, triangles) for each mesh node, placed as a viewer shows the file at rest.

    A plain mesh gets the transforms of its node and all ancestors. A skinned mesh gets those of its joints instead
    (glTF ignores the node of a skinned mesh). world=False returns the raw mesh-local positions.
    """
    g = GLB(path)
    nodes = g.doc.get('nodes', [])
    parent = {c: n for n, node in enumerate(nodes) for c in node.get('children', ())}

    def place(n):
        m = _local(nodes[n])
        while n in parent:
            n = parent[n]
            m = _local(nodes[n]) @ m
        return m

    out = {}
    for n, node in enumerate(nodes):
        if 'mesh' not in node:
            continue
        mesh = g.doc['meshes'][node['mesh']]
        if world and any(node.get('weights', mesh.get('weights', ()))):
            raise ValueError('a morph target is on by default; this reader does not apply morphs')
        for k, part in enumerate(mesh['primitives']):
            at = part['attributes']
            v = np.array(g.values(at['POSITION']), float)
            i = np.array(g.values(part['indices']), int).reshape(-1, 3) if 'indices' in part else np.arange(len(v)).reshape(-1, 3)
            if world:
                h = np.c_[v, np.ones(len(v))]
                if 'skin' in node:
                    skin = g.doc['skins'][node['skin']]
                    bind = np.array(g.values(skin['inverseBindMatrices']), float).reshape(-1, 4, 4).transpose(0, 2, 1) if 'inverseBindMatrices' in skin else [np.eye(4)] * len(skin['joints'])
                    move = np.array([place(j) @ b for j, b in zip(skin['joints'], bind)])
                    sets = range(sum(a.startswith('JOINTS_') for a in at))
                    joints = np.hstack([np.array(g.values(at[f'JOINTS_{s}']), int) for s in sets])
                    weights = np.hstack([np.array(g.values(at[f'WEIGHTS_{s}']), float) for s in sets])
                    if weights.sum(1).min() <= 0:
                        raise ValueError('a skinned vertex has no weight')
                    v = np.einsum('vj,vjab,vb->va', weights / weights.sum(1, keepdims=True), move[joints], h)[:, :3]
                else:
                    m = place(n)
                    v = (h @ m.T)[:, :3]
                    if np.linalg.det(m[:3, :3]) < 0:  # a mirrored node also turns its faces round
                        i = i[:, ::-1]
            out[f"{node.get('name', n)}/{k}"] = (v, i)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('glb', type=Path)
    ap.add_argument('--check', action='store_true', help='exit 1 unless every mesh is closed, outward and clean')
    args = ap.parse_args()
    reports = {name: mesh_report(*mesh) for name, mesh in read_glb(args.glb).items()}
    print(json.dumps(reports, indent=1))
    sys.exit(1 if args.check and not (reports and all(map(is_clean, reports.values()))) else 0)
