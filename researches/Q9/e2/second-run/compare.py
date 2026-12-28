"""`bendCorrection` under the contact rule of the first run: which triangle pairs cross only because of the correction?

    python researches/Q9/e2/second-run/compare.py      # under two minutes, writes compare.json

run.py counts all crossings. A correction can keep that total and still swap old crossings for new ones, so this
lists the pairs. It adds Pilot's left elbow, the joint of the first run: the arm and the coat sleeve over it.
Written after both results were known.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from run import JOINTS, below, bound, on, outline, rotation, size
from scene import File, unit, weld
from strict_crossing_gate import cross_exact, exact

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ANGLES = (45, 90, 112)  # 112 degrees is the first run's training pose
CASES = {
    "Pilot's elbow, arm and sleeve": {'file': 'dist/pilot/anime-pilot.glb', 'bones': ('upperarm_l', 'lowerarm_l', 'hand_l'), 'meshes': ('Torso', 'Coat'), 'helpers': ()},
    "Willow's elbow (sleeve)": {**JOINTS["Willow's elbow"], 'meshes': ('Bishop sleeve l',)},
    "Pilot's knee (trousers)": {**JOINTS["Pilot's knee"], 'meshes': ('Legs',)},
}


def pairs(x, t):
    """Triangle pairs of one mesh that cross; points at one place count as one point."""
    p = weld(x, 1e-7)
    q = np.zeros((p.max() + 1, 3))
    q[p] = x
    s = p[t]
    good = np.flatnonzero((s[:, 0] != s[:, 1]) & (s[:, 1] != s[:, 2]) & (s[:, 2] != s[:, 0]))
    return {tuple(sorted(k)) for k in good[exact(q, s[good], np.ones(len(good), bool))].tolist()}


def study(name):
    c = CASES[name]
    file = File(ROOT / c['file'])
    bind = bound(file)
    up, low, end = (bind[file.id[b]][:3, 3] for b in c['bones'])
    axis = unit(np.cross(low - up, end - low))
    if 'knee' in name and (rotation(axis, 90) @ (end - low))[2] > 0:
        axis = -axis
    along = unit(unit(low - up) + unit(end - low))
    axis = unit(axis - along * (axis @ along))
    child, helpers = below(file, file.id[c['bones'][1]]), [file.id[k] for k in c['helpers']]
    parts = {}
    for label in c['meshes']:
        n, _, p = file.parts(lambda s: s == label)[0]
        v, t = file.get(p['attributes']['POSITION']), file.triangles(p)
        joints, w = file.weights(n, p)
        arm = np.isin(joints, [*child, *helpers, file.id[c['bones'][0]]])
        near = np.linalg.norm(v - low, axis=1) < .22
        whole = near & ((w * arm).sum(1) > .5)
        parts[label] = v, t[whole[t].all(1)], (w * np.isin(joints, child)).sum(1) + .5 * (w * np.isin(joints, helpers)).sum(1)
    fixed = json.loads(subprocess.run(['node', HERE / 'arms.mjs'], check=True, capture_output=True, text=True, input=json.dumps({'jobs': [
        {'points': (v - low).tolist(), 'weights': w.tolist(), 'axis': axis.tolist(), 'angle': float(np.radians(a))} for a in ANGLES for v, _, w in parts.values()]})).stdout)
    out, k = {'hinge': np.round(axis, 3).tolist(), 'bend_in_the_rest_pose': round(float(np.degrees(np.arccos(unit(low - up) @ unit(end - low)))), 1), 'poses': {}}, 0
    for a in ANGLES:
        shape = {}
        for label, (v, t, w) in parts.items():
            def skin(x):
                return x * (1 - w[:, None]) + ((x - low) @ rotation(axis, a).T + low) * w[:, None]
            d = np.array(fixed[k])
            k += 1
            shape[label] = skin(v), skin(v + d), t, d
        row = {'depth_percent': {}, 'largest_shift_mm': {}, 'pairs': {}}
        for label, (one, two, t, d) in shape.items():
            v = parts[label][0]
            h = (v - low) @ along
            line = outline(v, t[np.linalg.norm(v[t].mean(1) - low, axis=1) < .11], h)
            base = size(on(line, v), axis)[0]
            row['depth_percent'][label] = [round(100 * size(on(line, x), axis)[0] / base, 1) for x in (one, two)]
            row['largest_shift_mm'][label] = round(float(np.linalg.norm(d[np.unique(t)], axis=1).max()) * 1000, 1)
            before, after = pairs(one, t), pairs(two, t)
            row['pairs'][label] = {'plain': len(before), 'corrected': len(after), 'new': len(after - before), 'gone': len(before - after)}
        if len(shape) == 2:
            (a1, a2, s, _), (b1, b2, r, _) = shape.values()
            before, after = ({tuple(q) for q in np.asarray(cross_exact(x, s, y, r)).tolist()} for x, y in ((a1, b1), (a2, b2)))
            row['pairs']['between the two'] = {'plain': len(before), 'corrected': len(after), 'new': len(after - before), 'gone': len(before - after)}
        out['poses'][a] = row
    return out


if __name__ == '__main__':
    result = {n: study(n) for n in CASES}
    (HERE / 'compare.json').write_text(json.dumps(result, indent=1) + '\n')
    for n, r in result.items():
        print(n, r['hinge'], r['bend_in_the_rest_pose'])
        for a, row in r['poses'].items():
            print('  ', a, row)
