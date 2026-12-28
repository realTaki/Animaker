"""Agent-tuned head rows against rows read off the outlines by a program.

Two scores are kept apart. `registered` slides the model sideways to its best
place in every view, which is all an uncalibrated AI sheet allows. `fixed`
uses the known camera and never moves anything. Each is measured on the ideal
cross-sections and on the mesh that `loft` writes to a GLB file.

Game heads need FBX files that you have downloaded yourself:
    python run.py --game FOLDER --output game-heads.json
"""
import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'base' / 'fit'), str(ROOT / 'base' / 'qa')]
from read_fbx import read_fbx  # noqa: E402
from mesh_report import is_clean, mesh_report, read_glb  # noqa: E402
from section_rows import extents, loft, rows_from_views, squareness, write_glb  # noqa: E402

SHEET = 'scratch/willow/inputs/views/head-bald/inferred-neutral-eight-view-v2.png'
TOP, BOTTOM = 70, 460  # sheet rows used: just above the crown to the neck
COLUMNS = {0: (50, 370), 45: (420, 750), 90: (800, 1130)}
EARS = (190, 270)  # rows, after TOP, where ears hide the cheek in the front view
NOSE = (206, 288)  # rows from the nose bridge to the upper lip in the side view

# Level views 0 and 90 give the rows and 45 gives p. The others play no part in the fit.
# A level outline at 180 - a is the mirror image of the one at a when the head is symmetric, and so is (a + 180, -e)
# of (a, e), so only views that show something new are listed: 0 to 90 when level, and no (90, -25) beside (90, 25).
USED = [(0, 0), (90, 0), (45, 0)]
LEVEL = [(yaw, 0) for yaw in (11, 23, 34, 56, 68, 79)]
RAISED = [(0, 25), (0, -25), (45, 25), (45, -25), (90, 25)]

SAMPLES = 'https://raw.githubusercontent.com/vrm-c/vrm-specification/94e82dd346fa6cf0337c4421728640e5252dd38e/samples/'
# Ear and nose ranges are fractions of the height, read from the front and side outlines only, before any score.
HEADS = {
    'Willow cage': {'nose': (180, 264)},
    'Seed-san': {'url': SAMPLES + 'Seed-san/vrm/Seed-san.vrm', 'sha256': '624d0d554bc205bbdc33e22a68a2c3c20edebb3e573011ead8878a65e5329b23', 'credit': 'Seed-san (c) VirtualCast, Inc., VRM Public License 1.0',
                 'parts': [('head', 0), ('head', 1)], 'neck': 1.302, 'ears': (.52, .75), 'nose': (.62, .76)},
    'pixiv sample': {'url': SAMPLES + 'VRM1_Constraint_Twist_Sample/vrm/VRM1_Constraint_Twist_Sample.vrm', 'sha256': '12c2b97e95e700783a6a550dc0eee2d7880aeedccef9ae67bc4c5a2f0f2631a2', 'credit': 'VRM1_Constraint_Twist_Sample (c) 2022 pixiv Inc., VRM Public License 1.0',
                     'parts': [('Face', 2), ('Face', 3), ('Body', 0), ('Body', 4)], 'neck': 1.325, 'ears': (.45, .72), 'nose': (.61, .72)},
}
# Genshin Impact heads from HJT Studio (https://hjtstudio.com/gi/10000007 and /10000027). Publisher-owned: the files,
# and pictures of them, stay out of this repository. Parts are (node, slot, triangle count of a connected piece or None).
# These heads have no skull: the face is an open shell and the hair closes the back.
LUMINE = '4ff5fbe182b1c16824cf5f661973b6d204281eb5cef58ad83edc26baf069d254'
NINGGUANG = 'f0fe5bcc8024ce0e3247df672189b1bc9dfad778c1ce898e5e5a11e537c8880d'
FACE = [('Face', 0, None), ('Face_Eye', 0, None), ('Brow', 0, None)]
GAME = {
    'Lumine, face shell': {'fbx': LUMINE, 'parts': [*FACE, ('Body', 1, 448)], 'neck': 1.285, 'ears': (.42, .68), 'nose': (.58, .72)},
    'Lumine, with hair': {'fbx': LUMINE, 'parts': [*FACE, ('Body', 1, 448), ('Body', 0, 1702), ('Body', 0, 215), ('Body', 0, 156)], 'neck': 1.285, 'nose': (.665, .78)},
    'Ningguang, face shell': {'fbx': NINGGUANG, 'parts': FACE, 'neck': 1.474, 'nose': (.61, .80)},
    'Ningguang, with hair': {'fbx': NINGGUANG, 'parts': [*FACE, ('Body', 0, 2592)], 'neck': 1.474, 'nose': (.689, .822)},
}


# --- the sheet -------------------------------------------------------------

def panel(yaw):
    a = np.asarray(Image.open(ROOT / SHEET).convert('RGB')).astype(int)[TOP:BOTTOM, slice(*COLUMNS[yaw])]
    ink = np.pad(np.abs(a - a[0, 0]).max(2) > 12, ((0, 1), (0, 0)), constant_values=True)
    m = ndi.binary_fill_holes(ink)[:-1]
    label, n = ndi.label(m)
    return label == 1 + int(np.argmax(ndi.sum(m, label, range(1, n + 1))))


# --- pictures of a model: ideal sections, or triangles -----------------------

def ideal(rows, shape, yaw, p, ridge, shift):
    y = np.arange(np.ceil(rows[0][0]), min(shape[0] - 1, rows[-1][0]) + .5)
    a, b = extents(rows, y, yaw, p, ridge)
    x, m = np.arange(shape[1]), np.zeros(shape, bool)
    m[y.astype(int)] = (x >= (a + shift)[:, None]) & (x < (b + shift)[:, None])
    return m


def silhouette(v, tri, shape, yaw, pitch=0, shift=(0, 0)):
    """Level or raised orthographic outline. v is x, y down, z towards the front; pitch > 0 looks down."""
    t, e = np.radians([yaw, pitch])
    near = v[:, 0] * np.sin(t) + v[:, 2] * np.cos(t)
    u = v[:, 0] * np.cos(t) - v[:, 2] * np.sin(t) + shift[0]
    w = v[:, 1] * np.cos(e) + near * np.sin(e) + shift[1]
    im = Image.new('1', shape[::-1])
    d = ImageDraw.Draw(im)
    for f in tri:
        d.polygon([(u[i], w[i]) for i in f], fill=1)
    return ndi.binary_fill_holes(np.asarray(im))


def exported(rows, p, ridge):
    """Loft at the default resolution, write a GLB, read it back. Returns vertices (y down), triangles and whether that same file is a clean solid."""
    down = np.array([1, -1, 1])
    v, faces = loft(np.asarray(rows, float) * [-1, 1, 1, 1], p, ridge=None if ridge is None or not len(ridge) else np.asarray(ridge) * [-1, 1])
    with tempfile.TemporaryDirectory() as d:
        write_glb(Path(d) / 'head.glb', v, faces, 'head')
        v, tri = read_glb(Path(d) / 'head.glb')['head/0']
    return v * down, tri, is_clean(mesh_report(v, tri))


# --- scores ------------------------------------------------------------------

def distance(model, ref, skip=None):
    """Two-way outline distance in percent of figure height."""
    edge = lambda m: m & ~ndi.binary_erosion(np.pad(m, 1, mode='edge'))[1:-1, 1:-1]
    e, f = edge(ref), edge(model)
    if skip:
        e[slice(*skip)] = f[slice(*skip)] = False
    d = np.r_[ndi.distance_transform_edt(~f)[e], ndi.distance_transform_edt(~e)[f]] / np.ptp(np.flatnonzero(ref.any(1))) * 100
    return {'mean': round(float(d.mean()), 3), 'p95': round(float(np.percentile(d, 95)), 3)}


def registered(draw, ref, skip=None):
    """Best whole-pixel sideways place for this view: an oracle, not camera accuracy."""
    ref = np.pad(ref, ((0, 0), (100, 100)))
    best = min((draw(ref.shape, s) for s in range(100, ref.shape[1] - 100)), key=lambda m: int((m ^ ref).sum()))
    return distance(best, ref, skip)


def slider(mask_of):
    """Draw a mesh once in the middle of a wide canvas, then cut the shifted window."""
    cache = {}

    def draw(shape, s):
        if shape not in cache:
            cache[shape] = mask_of((shape[0], 3 * shape[1]), shape[1] + shape[1] // 2)
        at = shape[1] + shape[1] // 2 - s
        return cache[shape][:, at:at + shape[1]]
    return draw


def sheet_study():
    views = {yaw: panel(yaw) for yaw in COLUMNS}
    arms = [(f'agent round {i + 1}', r, None) for i, r in enumerate(json.loads((HERE / 'agent_rows.json').read_text())['rounds'])]
    for name, tolerance, nose in (('program, 4 px', 4, ()), ('program, 2 px', 2, ()), ('program, 1 px', 1, ()), ('program, 2 px, nose apart', 2, [NOSE])):
        arms.append((name, *rows_from_views(views[0], views[90], [EARS], nose, tolerance)))
    out = []
    for name, rows, ridge in arms:
        v, tri, clean = exported(rows, .82, ridge)
        skip = lambda yaw: EARS if yaw == 0 else None
        out.append({'arm': name, 'rows': len(rows), 'clean_glb': clean,
                    'sections': {str(k): registered(lambda shape, s: ideal(rows, shape, k, .82, ridge, s), m, skip(k)) for k, m in views.items()},
                    'mesh': {str(k): registered(slider(lambda shape, s: silhouette(v, tri, shape, k, 0, (s, 0))), m, skip(k)) for k, m in views.items()}})
    return out


def fetch(name):
    """Download a sample model once into references-local/ (ignored by Git) and check its hash."""
    h = HEADS[name]
    path = ROOT / 'references-local' / h['url'].rsplit('/', 1)[1]
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(h['url'], timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != h['sha256']:
            raise ValueError('unexpected download for ' + name)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != h['sha256']:
        raise ValueError(f'{path} is not the expected file')
    return path


def cut(v, tri, floor):
    """Clip triangles at y = floor, so model and reference end on the same line."""
    out = []
    for t in v[tri]:
        poly = []
        for a, b in zip(t, np.roll(t, -1, 0)):
            if a[1] >= floor:
                poly.append(a)
            if (a[1] >= floor) != (b[1] >= floor):
                poly.append(a + (b - a) * (floor - a[1]) / (b[1] - a[1]))
        out += [[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)]
    out = np.array(out).reshape(-1, 3)
    return out, np.arange(len(out)).reshape(-1, 3)


def piece(mesh, slot, count):
    """Triangles of one material slot, or its connected piece with `count` triangles."""
    tri = mesh['triangles'][mesh['slot'] == slot]
    if count is None:
        return tri
    _, weld = np.unique(mesh['points'], axis=0, return_inverse=True)
    t = weld.reshape(-1)[tri]
    pairs = coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(weld.max() + 1,) * 2)
    label = connected_components(pairs)[1][t[:, 0]]
    found = [k for k, n in zip(*np.unique(label, return_counts=True)) if n == count]
    if len(found) != 1:
        raise ValueError(f'expected one piece of {count} triangles')
    return tri[label == found[0]]


def game_file(folder, sha256):
    for path in sorted(Path(folder).rglob('*.fbx')):
        if hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            return path
    raise FileNotFoundError(f'no FBX with SHA-256 {sha256} in {folder}')


def head(name, height=700, folder=None):
    """Real head as triangles in pixels: x, y down from the crown, z front."""
    h = {**HEADS, **GAME}[name]
    if name == 'Willow cage':  # this repository's own hand-authored cage
        data = ROOT / 'scratch/willow/profile'
        v = np.array(json.loads((data / 'head-cage-vertices.json').read_text()))
        faces = json.loads((data / 'head-cage-topology.json').read_text())['faces']
        tri = np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])
    elif 'fbx' in h:
        meshes = read_fbx(game_file(folder, h['fbx']))
        soup = np.vstack([meshes[node]['points'][piece(meshes[node], slot, count)] for node, slot, count in h['parts']]).reshape(-1, 3)
        v, tri = cut(soup, np.arange(len(soup)).reshape(-1, 3), h['neck'])
    else:
        meshes, parts, n = read_glb(fetch(name)), [], 0
        for node, k in h['parts']:
            p, t = meshes[f'{node}/{k}']
            parts.append((p, t + n))
            n += len(p)
        v, tri = cut(np.vstack([p for p, _ in parts]), np.vstack([t for _, t in parts]), h['neck'])
    scale = height / np.ptp(v[:, 1])
    return np.stack([v[:, 0], v[:, 1].max() - v[:, 1], v[:, 2]], 1) * scale, tri


def rest_shift(name):
    """How far the node, ancestor and joint transforms of a sample move each part above the neck cut, in percent of head height."""
    parts, neck = HEADS[name]['parts'], HEADS[name]['neck']
    local, rest = (read_glb(fetch(name), world=w) for w in (False, True))
    points = {f'{node}/{k}': (local[f'{node}/{k}'], rest[f'{node}/{k}']) for node, k in parts}
    tall = max(r[0][:, 1].max() for _, r in points.values()) - neck
    return {part: float(np.linalg.norm(a[0] - b[0], axis=1)[b[0][:, 1] > neck].max() / tall * 100) for part, (a, b) in points.items()}


def fit(name, truth, height=700):
    """Rows, nose ridge and squareness from the three used outlines."""
    h = {**HEADS, **GAME}[name]
    k = height / 390 if name == 'Willow cage' else height
    ears = [tuple(np.array(h['ears']) * k)] if 'ears' in h else []
    level = {yaw: truth[yaw, 0][250:250 + height] for yaw in (0, 45, 90)}
    rows, ridge = rows_from_views(level[0], level[90], ears, [tuple(np.array(h['nose']) * k)], 2, axis=550)
    return rows, ridge, squareness(rows, level[45], 45, ridge)[0], ears


def head_study(name, height=700, folder=None):
    v, tri = head(name, height, folder)
    shape, at = (height + 500, 1100), (550, 250)  # one camera for reference and model; nothing is moved
    truth = {view: silhouette(v, tri, shape, *view, at) for view in USED + LEVEL + RAISED}
    rows, ridge, fitted, ears = fit(name, truth, height)
    out = []
    for p, why in ((1.0, 'ellipse'), (.82, "agent's habit"), (fitted, 'fitted on 45')):
        mv, mt, clean = exported(rows, p, ridge)
        got = {view: silhouette(mv, mt, shape, *view, at) for view in truth}
        a = {'p': p, 'why': why, 'rows': len(rows), 'mesh_triangles': len(mt), 'mesh_clean_glb': clean,
             'sections': {f'{y},{e}': distance(np.pad(ideal(rows, (height, shape[1]), y, p, ridge, 550), ((250, 250), (0, 0))), truth[y, e]) for y, e in USED + LEVEL},
             'mesh': {f'{y},{e}': distance(got[y, e], truth[y, e]) for y, e in truth}}
        if ears:
            a['mesh_without_ear_rows'] = {f'{y},{e}': distance(got[y, e], truth[y, e], [int(r + 250) for r in ears[0]]) for y, e in USED + LEVEL}
        out.append(a)
    return {'head': name, 'triangles': len(tri), **({'rest_shift_percent': rest_shift(name)} if 'parts' in HEADS.get(name, {}) else {}), 'arms': out}


def average(scores, views):
    picked = [scores[f'{y},{e}'] for y, e in views]
    return float(np.mean([s['mean'] if isinstance(s, dict) else s for s in picked]))


def study():
    return {'sheet': sheet_study(), 'heads': [head_study(name) for name in HEADS]}


def means(h):
    """Short record: mean error per view only."""
    short = lambda scores: {view: s['mean'] for view, s in scores.items()}
    return {**h, 'arms': [{k: short(v) if isinstance(v, dict) else v for k, v in a.items() if k not in ('sections', 'mesh_triangles')} | {'sections_level': round(average(a['sections'], LEVEL), 3)} for a in h['arms']]}


def show(heads):
    for h in heads:
        for a in h['arms']:
            print(f"{h['head']:22} p={a['p']:<5}{a['why']:14} used {average(a['mesh'], USED):.2f} | untouched level: sections {average(a['sections'], LEVEL):.2f} mesh {average(a['mesh'], LEVEL):.2f}"
                  f" | untouched raised: mesh {average(a['mesh'], RAISED):.2f} | clean {a['mesh_clean_glb']}"
                  + (f" | level without ears {average(a['mesh_without_ear_rows'], LEVEL):.2f}" if 'mesh_without_ear_rows' in a else ''))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--output', type=Path)
    ap.add_argument('--game', type=Path, metavar='FOLDER', help='score only the game heads, from FBX files found in this folder')
    args = ap.parse_args()
    if args.game:
        result = [head_study(name, folder=args.game) for name in GAME]
        text = '[\n' + ',\n'.join(json.dumps(means(h)) for h in result) + '\n]\n'
        show(result)
    else:
        result = study()
        text = json.dumps(result, indent=1) + '\n'
        for r in result['sheet']:
            print(f"{r['arm']:26}{r['rows']:3} rows  clean {r['clean_glb']}  " + '  '.join(f"{k}: {r['sections'][k]['mean']:.2f} -> mesh {r['mesh'][k]['mean']:.2f}" for k in r['mesh']))
        show(result['heads'])
    if args.output:
        args.output.write_text(text)
