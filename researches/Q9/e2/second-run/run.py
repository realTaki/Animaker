"""Bend a real elbow and a real knee with and without the corrective shape.

    npm run willow:export && npm run pilot:export      # Pilot needs Node 24 to match its accepted file
    python researches/Q9/e2/second-run/run.py                     # about a minute; writes result.json and comparison.png
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / 'researches/Q10/e3'), str(ROOT / 'base/qa')]
from scene import Camera, File, join, raster, unit, weld  # noqa: E402
from strict_crossing_gate import cross_exact, exact  # noqa: E402

ANGLES = (45, 90, 120, 135)
ARMS = ['1 plain', '2 plain + loops', '3 correction', '4 correction + loops']
JOINTS = {
    "Willow's elbow": {'file': 'dist/willow/willow-wardrobe.glb', 'limb': 'Bishop sleeve l', 'bones': ('upperarm_l', 'lowerarm_l', 'hand_l'), 'helpers': (),
                       'clothes': ('Open mantle panel l', 'Mantle facing l', 'Mantle hem l', 'Broad mantle facing l', 'Falling tail dart l', 'Gathered linen cuff l', 'Sleeve tuck l'), 'yaw': 90},
    "Pilot's knee": {'file': 'dist/pilot/anime-pilot.glb', 'limb': 'Legs', 'bones': ('thigh_l', 'calf_l', 'foot_l'), 'helpers': ('knee_l_0', 'knee_l_1'), 'clothes': (), 'yaw': 90},
}


def rotation(axis, degrees):
    a = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def about(point, m):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = m, point - m @ point
    return out


def bound(file):
    """Put every bone back where the mesh was bound to it, so the file at rest shows the raw positions."""
    world = {}
    for skin in file.doc['skins']:
        for j, b in zip(skin['joints'], file.get(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)):
            world.setdefault(j, np.linalg.inv(b))
    now = file.world()
    done = {}

    def at(n):
        return world[n] if n in world else (at(file.parent[n]) if n in file.parent else np.eye(4)) @ np.linalg.inv(now[file.parent[n]] if n in file.parent else np.eye(4)) @ now[n]
    for n in world:
        done[n] = np.linalg.inv(at(file.parent[n]) if n in file.parent else np.eye(4)) @ world[n]
    for n, m in done.items():
        for k in ('translation', 'rotation', 'scale'):
            file.nodes[n].pop(k, None)
        file.nodes[n]['matrix'] = m.T.ravel().tolist()
    return world


def below(file, n):
    return [n] + [k for c in file.nodes[n].get('children', ()) for k in below(file, c)]


def cut(v, w, tri, height, extra):
    """Split every triangle that the plane `height == 0` crosses. `extra` holds more columns to mix along edges."""
    s = height.copy()
    s[np.abs(s) < 1e-9] = 1e-9
    made, out = {}, []
    v, w, extra, s = list(v), list(w), list(extra), s

    def point(a, b):
        key = (min(a, b), max(a, b))
        if key not in made:
            k = s[a] / (s[a] - s[b])
            made[key] = len(v)
            for column in (v, w, extra):
                column.append(column[a] * (1 - k) + column[b] * k)
        return made[key]
    for t in tri:
        side = s[t] > 0
        if side.all() or not side.any():
            out.append(t)
            continue
        i = int(np.flatnonzero(side == (side.sum() == 1))[0])  # the corner that is alone on its side
        a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
        p, q = point(a, b), point(a, c)
        out += [[a, p, q], [p, b, c], [p, c, q]]
    return np.array(v), np.array(w), np.array(out), np.array(extra)


def outline(v, tri, height):
    """The material points where a plane cuts a resting mesh, as (vertex a, vertex b, share of b)."""
    e = np.unique(np.sort(np.vstack([tri[:, [k, (k + 1) % 3]] for k in range(3)]), axis=1), axis=0)
    a, b = height[e[:, 0]], height[e[:, 1]]
    e = e[(a > 0) != (b > 0)]
    a, b = height[e[:, 0]], height[e[:, 1]]
    return e[:, 0], e[:, 1], a / (a - b)


def on(cutline, x):
    a, b, k = cutline
    return x[a] * (1 - k[:, None]) + x[b] * k[:, None]


def size(points, axis):
    """Greatest width of a cut seen along the hinge, and the area of its hull across that width and the hinge."""
    u = np.cross(axis, [0, 1, 0]) if abs(axis[1]) < .9 else np.cross(axis, [1, 0, 0])
    u = unit(u)
    q = points @ np.c_[u, np.cross(axis, u)]
    gap = q[:, None] - q[None]
    far = np.linalg.norm(gap, axis=2)
    i, j = np.unravel_index(far.argmax(), far.shape)
    wide = gap[i, j] / far[i, j]
    return float(far.max()), float(ConvexHull(np.c_[q @ wide, points @ axis]).volume)


def study(name, keep):
    c = JOINTS[name]
    file = File(ROOT / c['file'])
    bind = bound(file)
    up, low, end = (bind[file.id[b]][:3, 3] for b in c['bones'])
    axis = unit(np.cross(low - up, end - low))
    if name == "Pilot's knee":  # a shin folds backwards
        axis = axis if (rotation(axis, 90) @ (end - low))[2] < 0 else -axis
    along = unit(unit(low - up) + unit(end - low))
    axis = unit(axis - along * (axis @ along))
    n, _, part = file.parts(lambda s: s == c['limb'])[0]
    v, tri = file.get(part['attributes']['POSITION']), file.triangles(part)
    joints, w4 = file.weights(n, part)
    child = below(file, file.id[c['bones'][1]])
    helper = np.isin(joints, [file.id[k] for k in c['helpers']])
    w = (w4 * np.isin(joints, child)).sum(1) + .5 * (w4 * helper).sum(1)
    upper = file.id[c['bones'][0]]

    # Pieces of the mesh: the limb is the largest one at the joint, the rest is worn on it.
    place = weld(v)
    e = place[tri]
    piece = connected_components(coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 2]])), (place.max() + 1,) * 2))[1][place]
    t = (v - low) @ along
    beside = np.linalg.norm(v - low - np.outer(t, along), axis=1)
    here = (np.abs(t) < .03) & (beside < .095)
    limb = np.bincount(piece[here]).argmax()
    mine = (piece[tri[:, 0]] == limb) & (np.linalg.norm(v[tri].mean(1) - low, axis=1) < .30) & ((v[tri].mean(1) - low) @ np.array([1, 0, 0]) > -.075)
    ring = outline(v, tri[mine], t)
    depth0, _ = size(on(ring, v), axis)
    reach = depth0 / 2

    shapes = {}
    for loops in (False, True):
        V, W, T, X = v, w, tri, np.c_[t, beside]
        if loops:
            for h in (-reach / 4, reach / 4):
                near = X[T][:, :, 1].min(1) < .11
                nv, nw, nt, nx = cut(V, W, T[near], X[:, 0] - h, X)
                T = np.vstack([T[~near], nt])
                V, W, X = nv, nw, nx
        shapes[loops] = V, W, T
    jobs = [{'points': (V - low).tolist(), 'weights': W.tolist(), 'axis': axis.tolist(), 'angle': float(np.radians(a))} for V, W, _ in shapes.values() for a in ANGLES]
    fixed = json.loads(subprocess.run(['node', HERE / 'arms.mjs'], check=True, capture_output=True, text=True, input=json.dumps({'jobs': jobs})).stdout)
    fixes = {loops: [np.array(x) for x in fixed[k * 4:k * 4 + 4]] for k, loops in enumerate(shapes)}

    clothes = []
    for m, label, p in file.parts(lambda s: bool(c['clothes']) and s.startswith(c['clothes'])):
        clothes.append((label, m, p))

    # One file per mesh, written with two-bone weights and four targets, then read back.
    rows, pictures = [], []
    with tempfile.TemporaryDirectory() as folder:
        for loops, (V, W, T) in shapes.items():
            copy = File(ROOT / c['file'])
            bound(copy)
            m, _, p = copy.parts(lambda s: s == c['limb'])[0]
            skin = copy.doc['skins'][copy.nodes[m]['skin']]['joints']
            js = np.tile([skin.index(upper), skin.index(file.id[c['bones'][1]]), 0, 0], (len(V), 1))
            # The upper part keeps one bone here: in this test only the joint under study moves.
            at = len(copy.bin) + (-len(copy.bin) % 4)
            copy.bin += b'\0' * (at - len(copy.bin)) + js.astype('<u2').tobytes()
            copy.doc['bufferViews'].append({'buffer': 0, 'byteOffset': at, 'byteLength': len(V) * 8})
            copy.doc['accessors'].append({'bufferView': len(copy.doc['bufferViews']) - 1, 'componentType': 5123, 'count': len(V), 'type': 'VEC4'})
            which = len(copy.doc['accessors']) - 1
            p['attributes'] = {'POSITION': copy.add(V), 'JOINTS_0': which, 'WEIGHTS_0': copy.add(np.c_[1 - W, W, 0 * W, 0 * W])}
            p['indices'] = copy.add(T.ravel(), integer=True)
            p['targets'] = [{'POSITION': copy.add(f)} for f in fixes[loops]]
            copy.doc['meshes'][copy.nodes[m]['mesh']]['extras'] = {'targetNames': [f'bend_{a}' for a in ANGLES]}
            copy.save(Path(folder) / 'joint.glb')
            back = File(Path(folder) / 'joint.glb')
            m, _, p = back.parts(lambda s: s == c['limb'])[0]
            low_id = back.id[c['bones'][1]]
            still = back.world()
            above = still[back.parent[low_id]]
            T = back.triangles(p)
            X = (back.posed(m, p, still) - low)
            tt, bb = X @ along, np.linalg.norm(X - np.outer(X @ along, along), axis=1)
            # The same limb triangles as before, and the pieces worn on it.
            P = weld(back.posed(m, p, still), 1e-5)
            E = P[T]
            piece2 = connected_components(coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 2]])), (P.max() + 1,) * 2))[1][P]
            hub = (np.abs(tt) < .03) & (bb < .095)
            L = np.bincount(piece2[hub]).argmax()
            centre = X[T].mean(1)
            local = (np.linalg.norm(centre, axis=1) < .30) & (centre[:, 0] > -.075)
            body = T[(piece2[T[:, 0]] == L) & local]
            worn = T[(piece2[T[:, 0]] != L) & local & (np.linalg.norm(centre, axis=1) < 3 * reach)]
            cuts = [outline(X, body, tt - h) for h in np.linspace(-reach, reach, 9)]
            still_v = back.posed(m, p, still)
            base = [size(on(k, still_v), axis) for k in cuts]
            tight = body[np.linalg.norm(X[body].mean(1), axis=1) < 3 * reach]

            def pose(angle):
                r = about(low, rotation(axis, angle))
                return back.world({low_id: lambda m0: np.linalg.inv(above) @ r @ above @ m0})

            def measure(arm, angle, x, moved, other_v):
                now = [size(on(k, x), axis) for k in cuts]
                rows.append({'joint': name, 'arm': arm, 'angle': angle, 'depth_percent': round(100 * now[4][0] / base[4][0], 1), 'thinnest_cut_percent': round(100 * min(a[0] / b[0] for a, b in zip(now, base)), 1),
                             'area_percent': round(100 * now[4][1] / base[4][1], 1), 'self_crossings': crossings(x, tight),
                             'crossings_with_clothes': sum(len(cross_exact(x, tight, y, s)) for y, s in other_v) if other_v else None,
                             'shape_moves_far_away_mm': None if moved is None else round(float(np.linalg.norm(moved, axis=1)[np.abs(tt) > 2 * reach].max(initial=0)) * 1000, 2),
                             'shape_moves_at_most_mm': None if moved is None else round(float(np.linalg.norm(moved, axis=1).max()) * 1000, 1)})

            def dressed(world, x):
                out = [(x, worn)] if len(worn) else []
                for label, q, r in clothes:
                    y = back.posed(q, r, world)
                    s = back.triangles(r)
                    s = s[np.linalg.norm(y[s].mean(1) - low, axis=1) < 4 * reach]
                    if len(s):
                        out.append((y, s))
                return out
            for arm, use in ((ARMS[0 + loops], False), (ARMS[2 + loops], True)):
                for k, angle in enumerate((0, *ANGLES)):
                    world = pose(angle)
                    x = back.posed(m, p, world, [(k - 1, 1.)] if use and k else [])
                    plain = back.posed(m, p, world)
                    measure(arm, angle, x, x - plain if use else None, dressed(world, x))
                    if angle in (90, 135):
                        pictures.append((arm, angle, x, np.vstack([body, worn]) if len(worn) else body))
                if use:
                    world = pose(67.5)
                    x = back.posed(m, p, world, [(0, .5), (1, .5)])
                    measure(arm + ', blended', 67.5, x, None, None)
                    measure(ARMS[0 + loops], 67.5, back.posed(m, p, world), None, None)
            if c['helpers'] and not loops:
                # The model's own helper bones, as tasks/pilot/motion/knees.ts moves them.
                own = File(ROOT / c['file'])
                bound(own)
                q, _, r = own.parts(lambda s: s == c['limb'])[0]
                hinge, middle, hollow = own.id[c['bones'][1]], own.id[c['helpers'][0]], own.id[c['helpers'][1]]
                w0 = own.world()
                for angle in (0, *ANGLES):
                    half = np.cos(np.radians(angle) / 2)
                    out, room = min(.042, .046 * 2 * (1 - half * half)), max(.12, min(1, half) - 1.1 * np.sqrt(max(0, 1 - half * half)))

                    def push(m0, out=out, room=room):
                        m1 = m0.copy()
                        d = m0[:3, 3]
                        m1[:3, 3] = d * (1 + out / np.linalg.norm(d))
                        m1[:3, :3] = m0[:3, :3] @ np.diag([1, room, 1])
                        return m1
                    turn = lambda parent, a: (lambda m0: np.linalg.inv(parent) @ about(low, rotation(axis, a)) @ parent @ m0)  # noqa: E731
                    world = own.world({hinge: turn(w0[own.parent[hinge]], angle), middle: turn(w0[own.parent[middle]], angle / 2), hollow: push})
                    x = own.posed(q, r, world)
                    measure('5 own helper bones', angle, x, None, [(x, worn)])
                    if angle in (90, 135):
                        pictures.append(('5 own helper bones', angle, x, np.vstack([body, worn])))
    keep[name] = {'low': low, 'reach': reach, 'axis': axis, 'pictures': pictures, 'yaw': c['yaw'], 'aim': end - low, 'back': up - low}
    return {'joint': name, 'limb_radius_mm': round(reach * 1000, 1), 'vertices': len(v), 'triangles_added_by_loops': len(shapes[True][2]) - len(tri), 'hinge': np.round(axis, 3).tolist(), 'rows': rows}


def crossings(x, tri):
    """Strict crossings of one piece with itself. Points at the same place are one point, so neighbours across a seam do not count."""
    p = weld(x, 1e-7)
    keep = np.zeros((p.max() + 1, 3))
    keep[p] = x
    t = p[tri]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    return len(exact(keep, t, np.ones(len(t), bool)))


def picture(info):
    """Side views along the hinge, all arms at 90 and 135 degrees."""
    lines = []
    for angle in (90, 135):
        row = []
        for arm, a, x, tri in sorted(info['pictures'], key=lambda q: q[0]):
            if a != angle:
                continue
            cam = Camera(info['low'], .30, size=(640, 640))
            side = info['axis'] if info['axis'][0] > 0 else -info['axis']
            upv = unit(np.array([0, 1, 0]) - side * side[1])
            cam.axes = np.array([np.cross(upv, side), upv, side])
            hit, _, _ = raster(cam(x), tri, cam.size)
            p = x[tri]
            n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))[hit] @ cam.axes.T
            shade = .35 + .6 * np.clip(np.abs(n @ unit(np.array([-.4, .5, .8]))), 0, 1)
            im = Image.fromarray((np.where(hit >= 0, shade, .97) * 255).astype('u1')).resize((320, 320), Image.BOX)
            ImageDraw.Draw(im).text((8, 5), f'{arm}, {angle}°', fill=20, font=ImageFont.load_default(15))
            row.append(np.asarray(im))
        lines.append(np.hstack(row))
    return np.vstack(lines)


def verdict(joints):
    out = []
    for j in joints:
        at = {(r['arm'], r['angle']): r for r in j['rows']}
        one, two, three = (at[a, 90] for a in ARMS[:3])
        more = [a for a in ANGLES if at[ARMS[2], a]['self_crossings'] > at[ARMS[0], a]['self_crossings']]
        out.append({'joint': j['joint'], 'depth_at_90': three['depth_percent'], 'keeps_90_percent': three['depth_percent'] >= 90, 'more_self_crossings_at': more, 'beats_loops': three['depth_percent'] > two['depth_percent']})
    return {'joints': out, 'holds': all(o['keeps_90_percent'] and not o['more_self_crossings_at'] and o['beats_loops'] for o in out)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--output', type=Path, default=HERE / 'result.json')
    args = ap.parse_args()
    keep = {}
    joints = [study(n, keep) for n in JOINTS]
    result = {'joints': joints, 'verdict': verdict(joints)}
    args.output.write_text(json.dumps(result, indent=1) + '\n')
    lines = [picture(keep[n]) for n in JOINTS]
    wide = max(x.shape[1] for x in lines)
    Image.fromarray(np.vstack([np.pad(x, ((0, 0), (0, wide - x.shape[1])), constant_values=247) for x in lines])).save(HERE / 'comparison.png', optimize=True)
    for j in joints:
        print({k: v for k, v in j.items() if k != 'rows'})
        for r in sorted(j['rows'], key=lambda r: (r['angle'], r['arm'])):
            print('  ', list(r.values())[1:])
    print(json.dumps(result['verdict'], indent=1))
