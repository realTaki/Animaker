"""Does anything poke through while the face moves? Strict triangle crossings over a whole morph or clip, not only its ends.

    python base/qa/morph_sweep.py MODEL.glb --morph Blink --check
    python base/qa/morph_sweep.py MODEL.glb --morph Blink --with Joy=1 --moving 'Lash*'
    python base/qa/morph_sweep.py MODEL.glb --clip Talk --steps 25

Walks the weight from 0 to 1 (or the clip from start to end) in even steps and tests every triangle that moves, or the
--moving parts, against all other triangles of the model. Counts are compared with the first step: `new` pairs were not
there at rest, `gone` pairs were; --out lists both, because an equal total can hide one crossing that left and one that came.
Triangles that share a vertex number are never compared. Where the file splits a sheet at a texture seam the neighbours have
different numbers and are; `new_across_seams` counts those, so the total can be compared with a check on the unsplit mesh.

A blink with in-between targets goes through all of them: --morph Blink_1_3,Blink_2_3,Blink reaches the first at a third of the
way, the second at two thirds. One of them alone from 0 to 1 is a path the character never takes. If a clip drives it, use --clip.

Positions come from posed_glb.py: morphs, node transforms and skin, as a viewer applies them. Limits are those of the
crossing gate (triangle-crossings.md): no touching or coplanar faces, no clearance, nothing between two steps.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posed_glb import PosedGLB, join, wanted  # noqa: E402
from render_views import morph_weights  # noqa: E402
from strict_crossing_gate import exact  # noqa: E402


def sweep(poses, moving=(), steps=None):
    """`poses` is a list of part lists (the same parts in every step, the first is the rest). Returns one record per step.

    `moving` limits the tested side to these part names; without it every triangle that moves in any step is tested.
    """
    names = [p.name for p in poses[0]]
    if any([p.name for p in pose] != names for pose in poses):
        raise ValueError('every step needs the same parts')
    if any(not np.array_equal(p.triangles, q.triangles) or len(p.points) != len(q.points) for pose in poses for p, q in zip(poses[0], pose)):
        raise ValueError('the triangles changed between steps, so their numbers mean nothing')
    joined = [join(pose) for pose in poses]
    points, tri, owner = np.array([j[0] for j in joined]), joined[0][1], joined[0][2]
    local = np.arange(len(tri)) - np.searchsorted(owner, owner)
    size = np.ptp(points[0], axis=0).max()
    moved = np.abs(points - points[0]).max((0, 2)) > size * 1e-9
    chosen = moved[tri].any(1)
    if moving:
        chosen &= np.isin(owner, [k for k, n in enumerate(names) if wanted(n, moving)])
    if not chosen.any():
        raise ValueError('nothing moves; check the morph or clip and --moving')
    # Only triangles that come near the moving ones in some step can cross them.
    lo, hi = points[:, tri[chosen]].min((0, 1, 2)), points[:, tri[chosen]].max((0, 1, 2))
    corner = points[:, tri]
    near = ((corner.max((0, 2)) >= lo) & (corner.min((0, 2)) <= hi)).all(1) | chosen
    ids = np.flatnonzero(near)
    weld = np.unique(np.round(points[0] / (size * 1e-7)), axis=0, return_inverse=True)[1].reshape(-1)[tri]
    rest, out = None, []
    normal = lambda p: np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    first = normal(points[0][tri[chosen]])

    def by_part(pairs):
        found = {}
        for a, b in sorted(pairs):
            if names[owner[a]] > names[owner[b]]:
                a, b = b, a
            found.setdefault(f'{names[owner[a]]} x {names[owner[b]]}', []).append([int(local[a]), int(local[b])])
        return found
    for k, p in enumerate(points):
        pairs = {tuple(sorted((int(ids[a]), int(ids[b])))) for a, b in exact(p, tri[ids], chosen[ids])}
        rest = pairs if rest is None else rest
        n = normal(p[tri[chosen]])
        out.append({'step': steps[k] if steps else k, 'crossings': len(pairs), 'new': len(pairs - rest), 'gone': len(rest - pairs),
                    'new_across_seams': sum(bool(set(weld[a]) & set(weld[b])) for a, b in pairs - rest),
                    'zero_area': int((np.linalg.norm(n, axis=1) <= 1e-14 * size ** 2).sum()),
                    'turned_over_90_deg': int(((n * first).sum(1) < 0).sum()), 'new_pairs': by_part(pairs - rest), 'gone_pairs': by_part(rest - pairs)})
    return {'tested_triangles': int(chosen.sum()), 'against_triangles': int(near.sum()), 'steps': out}


def poses(model, steps, morph=(), also=None, clip=None, only=(), hide=(), keys=False):
    """Times or weights and the parts at each. In-between targets are always hit at full weight, clip keys only with `keys`."""
    if clip:
        at = np.linspace(0, model.clip_length(clip), steps)
        at = np.union1d(at, model.clip_keys(clip)) if keys else at
        return at, [model.parts(only, hide, also, clip=clip, time=t) for t in at]
    chains = [m.split(',') for m in morph]
    at = np.linspace(0, 1, steps)
    for c in chains:
        inner = [(k + 1) / len(c) for k in range(len(c) - 1)]
        at = np.union1d(at, [q for q in inner if np.abs(at - q).min() > 1e-9])
    return at, [model.parts(only, hide, {**(also or {}), **{n: max(0., 1 - abs(len(c) * w - k - 1)) for c in chains for k, n in enumerate(c)}}) for w in at]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('glb', type=Path)
    ap.add_argument('--morph', action='append', default=[], help='driven from 0 to 1, or A,B,C for in-betweens on one path; several run together')
    ap.add_argument('--clip', help='walk through this animation instead')
    ap.add_argument('--with', dest='also', action='append', default=[], metavar='NAME=WEIGHT', help='held during the whole sweep')
    ap.add_argument('--steps', type=int, default=19)
    ap.add_argument('--keys', action='store_true', help='also stop at every key of the clip')
    ap.add_argument('--moving', action='append', default=[], help='test only these parts against the rest')
    ap.add_argument('--only', action='append', default=[])
    ap.add_argument('--hide', action='append', default=[])
    ap.add_argument('--out', type=Path, help='write all numbers and pair lists here')
    ap.add_argument('--check', action='store_true', help='exit 1 when a new crossing appears')
    a = ap.parse_args()
    if bool(a.morph) == bool(a.clip):
        ap.error('give --morph or --clip')
    if a.steps < 3:
        ap.error('at least three steps, or the way between the ends is not seen')
    model = PosedGLB(a.glb)
    at, list_of_poses = poses(model, a.steps, a.morph, morph_weights(a.also), a.clip, a.only, a.hide, a.keys)
    got = sweep(list_of_poses, a.moving, [round(float(t), 4) for t in at])
    if a.out:
        a.out.write_text(json.dumps(got) + '\n')
    print(f"{got['tested_triangles']} moving triangles against {got['against_triangles']}; {got['steps'][0]['crossings']} crossings at rest")
    if a.clip:
        keys = model.clip_keys(a.clip)
        missed = int((np.abs(keys[:, None] - at).min(1) > 1e-6).sum())
        if missed:
            print(f'{missed} of the {len(keys)} key times of the clip lie between these steps; --keys stops at each of them')
    for s in got['steps'][1:]:
        worst = sorted(((len(v), k) for k, v in s['new_pairs'].items()), reverse=True)[:3]
        print(f"{s['step']:7.3f}  new {s['new']:4d}  gone {s['gone']:4d}  " + ', '.join(f'{k} {n}' for n, k in worst))
    sys.exit(1 if a.check and any(s['new'] for s in got['steps']) else 0)


if __name__ == '__main__':
    main()
