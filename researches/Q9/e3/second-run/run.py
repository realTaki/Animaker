"""One coat panel and one cape panel, made by hand and by `edgeSheet` from the same two borders.

    npm run willow:export && npm run pilot:export      # Pilot needs Node 24 to match its accepted file
    python researches/Q9/e3/second-run/run.py                     # writes result.json and comparison.png
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / 'researches/Q10/e3'), str(ROOT / 'base/qa')]
from mesh_report import is_clean, mesh_report  # noqa: E402
from scene import Camera, File, raster, unit, weld  # noqa: E402
from strict_crossing_gate import cross_exact  # noqa: E402

GAP, HIGH, QUICK = .006, 900, 300  # metres of clearance; picture height for scores and during the search
PANELS = {
    'Pilot coat': {
        'file': 'dist/pilot/anime-pilot.glb', 'node': 'Coat', 'grid': (51, 47), 'paper': 8, 'front': 0, 'side': 'l', 'sheet': 'tasks/pilot/inputs/views/body/full-body-four-view.png',
        # Camera yaw, the figure's box in the sheet, and on which side of the figure the panel makes the outline.
        'views': [('front', 0, (100, 10, 520, 830), 'right'), ('side', 90, (600, 10, 830, 830), 'right'), ('back', 180, (880, 10, 1290, 830), 'left')],
        'body': ('Torso', 'Legs'), 'rest': ('Hair', 'Face', 'Temporal'),
        'source': ('tasks/pilot/cloth/coat.ts', ['const LEFT = [', 'const SLIM', 'const FOLDS', 'const HEM = quick', 'TOP = quick'])},
    'Willow cape': {
        'file': 'dist/willow/willow-wardrobe.glb', 'node': 'Open mantle panel r', 'grid': (36, 33), 'paper': 8, 'front': 35, 'side': 'r', 'sheet': 'tasks/willow/inputs/views/body/full-body-four-view.png',
        'views': [('front', 0, (40, 20, 410, 1005), 'left'), ('side', 270, (780, 20, 1080, 1005), 'left'), ('back', 180, (1120, 20, 1500, 1005), 'right')],
        'body': ('Bare leg', 'Linen shorts', 'Turned shorts', 'Shorts', 'Bodice', 'Bound bodice', 'Front busk', 'Saddle belt', 'Belt welt', 'Linen chemise', 'Suede', 'Boot', 'Outsole', 'Turnover', 'Soft cuff', 'Folded cuff', 'Ankle', 'Ruched', 'Shoulders and nape'),
        'rest': ('Cream', 'Inner', 'Long', 'Front', 'Back curl', 'Spring', 'Explicit'),
        'source': ('tasks/willow/cloth/wardrobe.ts', ['function drapeShape'], 'tasks/willow/profile/wardrobe.ts', ['  mantle: [['])},
}


def rotation(axis, degrees):
    a, k = np.radians(degrees), np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def thin(line, tolerance=.003):
    """Fewest points of a polyline within a tolerance (Douglas-Peucker)."""
    if len(line) < 3:
        return line
    d = unit((line[-1] - line[0])[None])[0]
    q = line - line[0]
    off = np.linalg.norm(q - np.outer(np.clip(q @ d, 0, np.linalg.norm(line[-1] - line[0])), d), axis=1)
    k = int(off.argmax())
    return np.vstack([thin(line[:k + 1], tolerance)[:-1], thin(line[k:], tolerance)]) if off[k] > tolerance else line[[0, -1]]


def node_tool(jobs):
    return json.loads(subprocess.run(['node', HERE / 'arms.mjs'], check=True, capture_output=True, text=True, input=json.dumps({'jobs': jobs})).stdout)


def split(faces):
    return np.array([[f[0], f[k], f[k + 1]] for f in faces for k in range(1, len(f) - 1)])


class Scene:
    """The character in the pose its meshes are bound in, with the parts that matter here."""

    def __init__(self, name):
        self.c = c = PANELS[name]
        self.file = f = File(ROOT / c['file'])
        self.bone = {}
        for skin in f.doc['skins']:
            for j, b in zip(skin['joints'], f.get(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)):
                self.bone.setdefault(j, np.linalg.inv(b))
        self.panel = f.parts(lambda s: s == c['node'])[0]
        self.parts = {}
        for group in ('body', 'rest'):
            self.parts[group] = [(p[0], p[1], p[2], f.get(p[2]['attributes']['POSITION']), f.triangles(p[2])) for p in f.parts(lambda s: s.startswith(c[group])) if 'skin' in f.nodes[p[0]] and 'ink' not in p[1]]
        w, h = c['grid']
        v = f.get(self.panel[2]['attributes']['POSITION'])
        order = np.arange(w * h)
        if c['node'] == 'Coat':  # the exporter wrote its first two rows interleaved
            order[:2 * w] = [0, 1, *range(4, 2 * w, 2), 2, 3, *range(5, 2 * w, 2)]
        self.grid = v[order].reshape(h, w, 3)
        steps = [np.linalg.norm(np.diff(self.grid, axis=k), axis=2) for k in (0, 1)]
        assert all(x.max() < .06 for x in steps), 'the panel is not a regular grid in this order'
        joints, weights = f.weights(self.panel[0], self.panel[2])
        self.names = joints[order].reshape(h, w, -1), weights[order].reshape(h, w, -1)
        t = f.triangles(self.panel[2])
        # The hand-made panel on its own: both faces of the flap and its rim.
        place = weld(v)
        if c['node'] == 'Coat':
            mine = np.isin(t, np.arange(2 * w * h)).all(1) | np.isin(place[t], place[:2 * w * h]).all(1)
            t = t[mine]
        self.hand = v, t, joints, weights
        if c['front']:  # run from the front edge to the back, from the top down
            self.grid, self.names = self.grid[:, ::-1], tuple(x[:, ::-1] for x in self.names)
        self.grid, self.names = self.grid[::-1], tuple(x[::-1] for x in self.names)

    def capsules(self):
        """Limbs and trunk along the bones; the radius is the 95th percentile of the body's distance from the bone."""
        s = self.c['side']
        at = lambda n: self.bone[self.file.id[n]][:3, 3]  # noqa: E731
        v = np.vstack([p[3] for p in self.parts['body']])
        lines = [(at('pelvis') + [0, .12, 0], at('spine_03')), (at('pelvis') + [0, -.03, 0], at('pelvis') + [0, .10, 0])]
        for k in 'lr':
            lines += [(at('thigh_' + k), at('calf_' + k)), (at('calf_' + k), at('foot_' + k))]
        out = []
        for k in 'lr':  # added after the first run: both garments hang under or round the arms
            lines += [(at('upperarm_' + k), at('lowerarm_' + k)), (at('lowerarm_' + k), at('hand_' + k))]
        for n, (a, b) in enumerate(lines):
            d = b - a
            t = (v - a) @ d / (d @ d)
            q = np.linalg.norm(v - a - np.clip(t, 0, 1)[:, None] * d, axis=1)
            if n >= 6:
                near = (t > .25) & (t < 1) & (q < .08) & (np.abs(v[:, 0]) > .13)
                if near.sum() > 20:  # Willow has no arm below the sleeve's top
                    out.append({'a': a.tolist(), 'b': b.tolist(), 'r': float(np.percentile(q[near], 95))})
                continue
            arm = np.abs(v[:, 0]) > .17
            near = (t > 0) & (t < 1) & ~arm & ((np.sign(v[:, 0]) == np.sign(a[0])) if abs(a[0]) > .02 else True)
            out.append({'a': a.tolist(), 'b': b.tolist(), 'r': float(np.percentile(q[near], 95))})
        return out

    def carried(self, u, v):
        """Bones and weights at a place of the hand-made panel; `u` across from the front edge, `v` down from the top."""
        h, w = self.grid.shape[:2]
        i, j = np.clip(np.rint(u * (w - 1)), 0, w - 1).astype(int), np.clip(np.rint(v * (h - 1)), 0, h - 1).astype(int)
        return self.names[0][j, i], self.names[1][j, i]

    def pose(self, turns):
        """World matrix per bone times its inverse bind matrix. `turns` lists (bone, axis, degrees)."""
        f, turn = self.file, {n: rotation(np.array(a, float), d) for n, a, d in turns}
        out = {}

        def world(n):
            if n in out:
                return out[n]
            up = f.parent.get(n)
            up = world(up) if up in self.bone else np.eye(4)
            m = np.eye(4)
            name = f.nodes[n].get('name')
            if name in turn:
                at = self.bone[n][:3, 3]
                m[:3, :3], m[:3, 3] = turn[name], at - turn[name] @ at
            out[n] = up @ m
            return out[n]
        table = np.tile(np.eye(4), (len(f.nodes), 1, 1))
        for n in self.bone:
            table[n] = world(n)
        return table


def move(table, v, joints, weights):
    m = np.einsum('vj,vjab->vab', weights, table[joints])
    return np.einsum('vab,vb->va', m[:, :3, :3], v) + m[:, :3, 3]


def drawn(c):
    """The drawn figure per view as a mask. The paper is taken from a border strip of the box and its grain from the same strip,
    so that pale hair on cream and a white coat on grey still count as figure."""
    a = np.asarray(Image.open(ROOT / c['sheet']).convert('RGB')).astype(float)
    out = {}
    for name, _, (x0, y0, x1, y1), side in c['views']:
        cut = ndi.uniform_filter(a[y0:y1, x0:x1], (3, 3, 0))
        strip = np.vstack([cut[:, :6].reshape(-1, 3), cut[:, -6:].reshape(-1, 3)])
        ground = np.median(strip, axis=0)
        limit = max(c['paper'], 1.5 * np.percentile(np.abs(strip - ground).max(1), 99))
        m = ndi.binary_fill_holes(ndi.binary_closing(np.abs(cut - ground).max(2) > limit, iterations=2))
        m = ndi.binary_opening(m, iterations=1)
        label, n = ndi.label(m)
        size = ndi.sum(m, label, range(1, n + 1))
        m = np.isin(label, 1 + np.flatnonzero(size > .01 * size.max()))
        out[name] = m
    return out


def profile(m, side, crown=None):
    """Height of each row (share of the figure) and its outer edge measured from the middle of the boots."""
    rows = np.flatnonzero(m.any(1))
    top, sole = rows[0], rows[-1] + 1
    tall = sole - top
    boots = m[int(sole - .10 * tall):sole]
    x = np.flatnonzero(boots.any(0))
    middle = (x[0] + x[-1] + 1) / 2
    edge = np.array([(np.flatnonzero(r)[-1] + 1 if side == 'right' else np.flatnonzero(r)[0]) if r.any() else np.nan for r in m[top:sole]])
    return (sole - np.arange(top, sole) - .5) / tall, (edge - middle) / tall


def outline(scene, view, panel, high_px=HIGH):
    """The same profile for the model. The figure without its clothes gives scale and place."""
    name, yaw, box, side = view
    feet = [(v, t) for _, _, _, v, t in scene.parts['body'] + scene.parts['rest']]
    low, high = min(v[:, 1].min() for v, _ in feet), max(v[:, 1].max() for v, _ in feet)
    cam = Camera([0, (low + high) / 2, 0], (high - low) * 1.02, yaw, 0, (high_px, high_px))
    key = (name, high_px)
    if key not in scene.__dict__.setdefault('masks', {}):
        m = np.zeros((high_px, high_px), bool)
        for v, t in feet:
            m |= raster(cam(v), t, cam.size)[0] >= 0
        scene.masks[key] = m
    m = scene.masks[key] | (raster(cam(panel[0]), panel[1], cam.size)[0] >= 0)
    rows = np.flatnonzero(scene.masks[key].any(1))
    m[rows[-1] + 1:] = False
    return profile(m, side)


def error(scene, panel, high_px=HIGH):
    """Mean sideways distance to the drawing, percent of figure height, per view."""
    out = {}
    for view in scene.c['views']:
        if view[0] not in scene.__dict__.setdefault('sheet', {}):
            m = drawn(scene.c)[view[0]]
            h, e = profile(m, view[3])
            scene.sheet[view[0]] = h, e
        h0, e0 = scene.sheet[view[0]]
        h, e = outline(scene, view, panel, high_px)
        at = np.linspace(*scene.range[view[0]], 200)
        a, b = np.interp(at, h0[::-1], e0[::-1]), np.interp(at, h[::-1], e[::-1])
        out[view[0]] = float(np.abs(a - b).mean() * 100)
    return out


def hem_range(scene):
    """From the lowest place where the drawn cloth still makes the outline up to just below the hands. Read from the drawing only."""
    out = {}
    for view in scene.c['views']:
        h, e = profile(drawn(scene.c)[view[0]], view[3])
        sign = 1 if view[3] == 'right' else -1
        boot = np.nanmax((e * sign)[(h > .02) & (h < .10)])
        low = h[(e * sign > boot + .015) & (h > .08) & (h < .45)].min()
        out[view[0]] = (float(low), scene.hands)
    return out


def sheets(scene, borders, options):
    """One or more `edgeSheet`s side by side, joined to one mesh with bones and weights."""
    jobs = [{'left': a.tolist(), 'right': b.tolist(), 'options': o} for a, b, o in zip(borders[:-1], borders[1:], options)]
    v, t, joints, weights, count = [], [], [], [], 0
    share = np.linspace(0, 1, len(borders)) if len(borders) != len(scene.cuts.get(len(borders), [])) else np.array(scene.cuts[len(borders)])
    for k, made in enumerate(node_tool(jobs)):
        x, f = np.array(made['vertices']), split(made['faces'])
        across, down = made['across'], made['down']
        u, d = np.tile(np.arange(across + 1) / across, down + 1), np.repeat(np.arange(down + 1) / down, across + 1)
        j, w = scene.carried(np.tile(share[k] + u * (share[k + 1] - share[k]), 2), np.tile(d, 2))
        v.append(x), t.append(f + count), joints.append(j), weights.append(w)
        count += len(x)
    return np.vstack(v), np.vstack(t), np.vstack(joints), np.vstack(weights)


def numbers(where, starts):
    """Numeric literals in the statements or functions that begin with the given text."""
    text = (ROOT / where).read_text()
    total = 0
    for s in starts:
        at = text.index(s)
        body = text[at:]
        open_, close = ('{', '}') if s.startswith('function') else ('[', ']')
        depth, k = 0, body.index(open_)
        for end in range(k, len(body)):
            depth += (body[end] == open_) - (body[end] == close)
            if depth == 0:
                break
        total += len(re.findall(r'(?<![\w.])\d*\.?\d+', re.sub(r'//.*', '', body[k:end])))
    return total


def close(v, t, w, s, slack=0.):
    """Triangles of (v, t) that could reach (w, s) within `slack`; a cheap filter that can only keep too many."""
    a, b = v[t], w[s]
    ca, cb = a.mean(1), b.mean(1)
    ra, rb = np.linalg.norm(a - ca[:, None], axis=2).max(1), np.linalg.norm(b - cb[:, None], axis=2).max(1)
    return t[cKDTree(cb).query(ca)[0] <= ra + rb.max() + slack]


def crossed(cloth, body):
    """Strict crossings between the panel and every body part."""
    total = 0
    for y, s in body:
        a, b = close(*cloth, y, s), close(y, s, *cloth)
        total += len(cross_exact(cloth[0], a, y, b)) if len(a) and len(b) else 0
    return total


def near(body, cloth):
    """Smallest distance from cloth to body in mm, on points spread densely over both."""
    def cover(v, t):
        n = 4
        w = np.array([(i / n, j / n, 1 - i / n - j / n) for i in range(n + 1) for j in range(n + 1 - i)])
        return np.einsum('kc,tcd->tkd', w, v[t]).reshape(-1, 3)
    points = cover(*cloth)
    first = min(cKDTree(points).query(y[np.unique(s)])[0].min() for y, s in body)  # an upper bound, to leave out far triangles
    kept = [cover(y, k) for y, s in body if len(k := close(y, s, *cloth, first))]
    return float(cKDTree(np.vstack(kept)).query(points)[0].min() * 1000)


def poses(side):
    x = [1, 0, 0]
    out = {'rest': []}
    out['crouch'] = [(b + k, x, d) for k in 'lr' for b, d in (('thigh_', -80), ('calf_', 100))]
    for name, ahead, behind in (('step, panel leg ahead', side, 'lr'[side == 'l']), ('step, panel leg behind', 'lr'[side == 'l'], side)):
        out[name] = [('thigh_' + ahead, x, -30), ('thigh_' + behind, x, 25), ('calf_' + behind, x, 30)]
    out['raised arms'] = [('upperarm_l', [0, 0, 1], 80), ('upperarm_r', [0, 0, 1], -80)]
    return out


def study(name, keep):
    scene = Scene(name)
    c, file = scene.c, scene.file
    body_v = np.vstack([p[3] for p in scene.parts['body'] + scene.parts['rest']])
    low, high = body_v[:, 1].min(), body_v[:, 1].max()
    scene.cuts = {}
    scene.hands = min(.45, float((.790 - low) / (high - low)))  # both the models' and the drawings' hands end above this
    scene.range = hem_range(scene)
    g = scene.grid
    borders = [thin(g[:, 0]), thin(g[:, -1])]
    avoid = scene.capsules()
    base = {'avoid': avoid, 'gap': GAP}
    side = 1 if c['side'] == 'l' else -1

    def best(cut_lines, folds):
        """Search bulge and outward direction per sheet for the smallest outline error against the drawing."""
        options = [{**base, 'outward': [side, 0, 0], 'bulge': 0., 'depth': 0.} for _ in cut_lines[:-1]]
        for k in range(len(options)):
            middle = (cut_lines[k][len(cut_lines[k]) // 2] + cut_lines[k + 1][len(cut_lines[k + 1]) // 2]) / 2
            options[k]['outward'] = unit((middle * [1, 0, 1])[None])[0].tolist()
        score = lambda o: float(np.mean(list(error(scene, sheets(scene, cut_lines, o), QUICK).values())))  # noqa: E731
        now = score(options)
        for step, swing in ((.05, 40), (.025, 20), (.0125, 10), (.006, 5)):
            for k in range(len(options)):
                improved = True
                while improved:
                    improved = False
                    for db, da in ((step, 0), (-step, 0), (0, swing), (0, -swing)):
                        trial = [dict(o) for o in options]
                        trial[k]['bulge'] = trial[k]['bulge'] + db
                        trial[k]['outward'] = (rotation(np.array([0, 1, 0.]), da) @ np.array(trial[k]['outward'])).tolist()
                        if trial[k]['bulge'] < 0:
                            continue
                        s = score(trial)
                        if s < now - 1e-4:
                            now, options, improved = s, trial, True
        if folds:
            options = [{**o, 'folds': 3, 'depth': .015} for o in options]
        return options

    plain = best(borders, False)
    arms = {'1 hand-made': (scene.hand, None), '2 edgeSheet, no folds': (sheets(scene, borders, plain), (borders, plain)),
            '3 edgeSheet, folds': (sheets(scene, borders, [{k: v for k, v in o.items() if k != 'depth'} for o in plain]), (borders, plain))}
    arms['extra: 2 without arm capsules'] = sheets(scene, borders, [{**plain[0], 'avoid': avoid[:6]}]), (borders, plain)
    for pieces in (2, 3, 4):
        columns = np.rint(np.linspace(0, g.shape[1] - 1, pieces + 1)).astype(int)
        scene.cuts[pieces + 1] = (columns / (g.shape[1] - 1)).tolist()
        lines = [thin(g[:, k]) for k in columns]
        o = best(lines, False)
        arms[f'extra: {pieces} sheets, no folds'] = (sheets(scene, lines, o), (lines, o))

    tables = {k: scene.pose(t) for k, t in poses(c['side']).items()}
    rows = []
    source = c['source']
    by_hand = sum(numbers(a, b) for a, b in zip(source[::2], source[1::2]))
    for arm, ((v, t, joints, weights), made) in arms.items():
        # Through a file: the panel replaces the hand-made one in the character's GLB, and is read back.
        copy = File(ROOT / c['file'])
        n = len(copy.nodes)
        used = np.unique(joints)
        skin = copy.doc['skins'][copy.nodes[scene.panel[0]]['skin']]['joints']
        at = len(copy.bin) + (-len(copy.bin) % 4)
        copy.bin += b'\0' * (at - len(copy.bin)) + np.vectorize({int(j): skin.index(int(j)) for j in used}.get)(joints[:, :4]).astype('<u2').tobytes()
        copy.doc['bufferViews'].append({'buffer': 0, 'byteOffset': at, 'byteLength': len(v) * 8})
        copy.doc['accessors'].append({'bufferView': len(copy.doc['bufferViews']) - 1, 'componentType': 5123, 'count': len(v), 'type': 'VEC4'})
        which = len(copy.doc['accessors']) - 1
        copy.doc['meshes'].append({'primitives': [{'attributes': {'POSITION': copy.add(v), 'JOINTS_0': which, 'WEIGHTS_0': copy.add(weights[:, :4])}, 'indices': copy.add(t.ravel(), integer=True)}]})
        copy.nodes.append({'name': 'PANEL', 'mesh': len(copy.doc['meshes']) - 1, 'skin': copy.nodes[scene.panel[0]]['skin']})
        copy.doc['scenes'][0]['nodes'].append(n)
        with tempfile.TemporaryDirectory() as folder:
            copy.save(Path(folder) / 'panel.glb')
            back = File(Path(folder) / 'panel.glb')
        q, _, p = back.parts(lambda s: s == 'PANEL')[0]
        v, t = back.get(p['attributes']['POSITION']), back.triangles(p)
        joints, weights = back.weights(q, p)
        report = mesh_report(v, t)
        e = error(scene, (v, t))
        row = {'panel': name, 'arm': arm, 'outline_error_percent': {**{k: round(x, 2) for k, x in e.items()}, 'mean': round(float(np.mean(list(e.values()))), 2)}, 'triangles': len(t),
               'clean_solid': is_clean(report), 'report': {k: report[k] for k in ('openEdges', 'overSharedEdges', 'folds', 'selfCrossings', 'zeroArea', 'wronglyTurnedEdges')},
               'hand_set_values': by_hand if made is None else int(sum(b.size for b in made[0]) + (2 if arm[0] == '3' else 0) + 2),
               'found_by_program': 0 if made is None else 2 * len(made[1])}
        for pose, table in tables.items():
            x = move(table, v, joints, weights)
            body = [(move(table, b[3], *file.weights(b[0], b[2])), b[4]) for b in scene.parts['body']]
            row[pose] = {'crossings': crossed((x, t), body), 'clearance_mm': round(near(body, (x, t)), 1)}
        rows.append(row)
        keep.setdefault(name, []).append((arm, v, t))
    keep[name + ' scene'] = scene
    return {'panel': name, 'border_points': [len(b) for b in borders], 'rows_compared': scene.range, 'capsules_measured': [round(k['r'], 3) for k in avoid],
            'found': {'bulge': round(plain[0]['bulge'], 4), 'outward': np.round(plain[0]['outward'], 3).tolist()}, 'arms': rows}


def picture(name, keep):
    scene, lines = keep[name + ' scene'], []
    body = [(v, t) for _, _, _, v, t in scene.parts['body'] + scene.parts['rest']]
    v0 = np.vstack([v for v, _ in body])
    low, high = v0[:, 1].min(), v0[:, 1].max()
    for view in [*scene.c['views']]:
        row = []
        for arm, v, t in keep[name]:
            cam = Camera([0, low + (high - low) * .42, 0], (high - low) * .86, view[1], 0, (760, 560))
            pic, front = np.full((760, 560, 3), .97), np.full((760, 560), -np.inf)
            for (x, s), tint in [*((b, (.62, .60, .66)) for b in body), ((v, t), (.72, .80, .92))]:
                hit, _, near_ = raster(cam(x), s, cam.size)
                p = x[s]
                n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))[hit] @ cam.axes.T
                shade = (.45 + .55 * np.clip(np.abs(n @ unit(np.array([-.4, .5, .8]))), 0, 1))[..., None] * np.array(tint)
                on = (hit >= 0) & (near_ > front)
                pic[on], front[on] = shade[on], near_[on]
            im = Image.fromarray((pic * 255).astype('u1')).resize((280, 380), Image.BOX)
            d = ImageDraw.Draw(im)
            d.text((6, 4), arm.replace('extra: ', '') + f', {view[0]}', fill=(20, 20, 20), font=ImageFont.load_default(13))
            # The drawing's outer edge in red.
            h0, e0 = scene.sheet[view[0]]
            span = scene.range[view[0]]
            k = (h0 >= span[0]) & (h0 <= span[1])
            y = 190 - ((low + h0[k] * (high - low)) - (low + (high - low) * .42)) * 380 / ((high - low) * .86)
            feet = scene.masks[view[0], HIGH]
            r = np.flatnonzero(feet.any(1))
            f = np.flatnonzero(feet[int(r[-1] + 1 - .10 * (r[-1] + 1 - r[0])):r[-1] + 1].any(0))
            middle = ((f[0] + f[-1] + 1) / 2 - HIGH / 2) / HIGH * (high - low) * 1.02
            xx = 140 + (middle + e0[k] * (high - low)) * 380 / ((high - low) * .86)
            d.line(list(zip(xx.tolist(), y.tolist())), fill=(225, 30, 40), width=2)
            row.append(np.asarray(im))
        lines.append(np.hstack(row))
    return np.vstack(lines)


def verdict(panels):
    out = []
    for p in panels:
        hand, two, three = p['arms'][:3]
        out.append({'panel': p['panel'], **{a['arm'][0]: {'outline_ok': a['outline_error_percent']['mean'] <= hand['outline_error_percent']['mean'] + .5, 'no_crossing_at_rest': a['rest']['crossings'] == 0, 'not_more_values': a['hand_set_values'] <= hand['hand_set_values']} for a in (two, three)}})
    return {'panels': out, 'holds': all(all(o[k].values()) for o in out for k in '23')}


def reading():
    """The sheets with the outline that `drawn` read (red) and the rows that are scored (green), so a wrong reading shows."""
    tiles = []
    for name, c in PANELS.items():
        sheet, masks = np.asarray(Image.open(ROOT / c['sheet']).convert('RGB')), drawn(c)
        with open(HERE / 'result.json') as f:
            scored = next(p for p in json.load(f)['panels'] if p['panel'] == name)['rows_compared']
        for view, _, (x0, y0, x1, y1), side in c['views']:
            m, cut = masks[view], sheet[y0:y1, x0:x1].copy()
            rows = np.flatnonzero(m.any(1))
            for y in rows:
                x = np.flatnonzero(m[y])[-1 if side == 'right' else 0]
                height = (rows[-1] + 1 - y - .5) / (rows[-1] + 1 - rows[0])
                cut[y, max(0, x - 2):x + 3] = (20, 160, 60) if scored[view][0] <= height <= scored[view][1] else (225, 30, 40)
            tiles.append(Image.fromarray(cut).resize((round(cut.shape[1] * 520 / cut.shape[0]), 520), Image.LANCZOS))
    return np.hstack([np.asarray(t) for t in tiles])


def job(name):
    keep = {}
    return study(name, keep), picture(name, keep)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--output', type=Path, default=HERE / 'result.json')
    args = ap.parse_args()
    with Pool(2) as pool:
        done = pool.map(job, PANELS)
    panels, strips = [d[0] for d in done], [d[1] for d in done]
    result = {'panels': panels, 'verdict': verdict(panels)}
    args.output.write_text(json.dumps(result, indent=1) + '\n')
    Image.fromarray(np.vstack(strips)).save(HERE / 'comparison.png', optimize=True)
    Image.fromarray(reading()).save(HERE / 'drawn-outlines.jpg', quality=90)
    for p in panels:
        print({k: v for k, v in p.items() if k != 'arms'})
        for a in p['arms']:
            print('  ', a)
    print(json.dumps(result['verdict'], indent=1))
