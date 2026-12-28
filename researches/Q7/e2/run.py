"""Agent-tuned head rows against rows read off the outlines by a program.

Two scores are kept apart. `registered` slides the model sideways to its best
place in every view, which is all an uncalibrated AI sheet allows. `fixed`
uses the known camera and never moves anything. Each is measured on the ideal
cross-sections and on the mesh that `loft` writes to a GLB file.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'base' / 'fit'), str(ROOT / 'base' / 'qa')]
from mesh_report import is_clean, mesh_report, read_glb  # noqa: E402
from section_rows import extents, loft, rows_from_views, squareness, write_glb  # noqa: E402

SHEET = 'scratch/willow/inputs/views/head-bald/inferred-neutral-eight-view-v2.png'
TOP, BOTTOM = 70, 460  # sheet rows used: just above the crown to the neck
COLUMNS = {0: (50, 370), 45: (420, 750), 90: (800, 1130)}
EARS = (190, 270)  # rows, after TOP, where ears hide the cheek in the front view
NOSE = (206, 288)  # rows from the nose bridge to the upper lip in the side view

# Level views 0 and 90 give the rows and 45 gives p. All others were left alone until the scores were written.
LEVEL = [(yaw, 0) for yaw in (0, 45, 90, 23, 68, 113, 135, 158)]
RAISED = [(0, 25), (45, 25), (135, 25), (45, -25), (90, -25)]
USED = LEVEL[:3]

SAMPLES = 'https://raw.githubusercontent.com/vrm-c/vrm-specification/94e82dd346fa6cf0337c4421728640e5252dd38e/samples/'
# Ear and nose ranges are fractions of the height, read from the front and side outlines only, before any score.
HEADS = {
    'Willow cage': {'nose': (180, 264)},
    'Seed-san': {'url': SAMPLES + 'Seed-san/vrm/Seed-san.vrm', 'sha256': '624d0d554bc205bbdc33e22a68a2c3c20edebb3e573011ead8878a65e5329b23', 'credit': 'Seed-san (c) VirtualCast, Inc., VRM Public License 1.0',
                 'parts': [('head', 0), ('head', 1)], 'neck': 1.302, 'ears': (.52, .75), 'nose': (.62, .76)},
    'pixiv sample': {'url': SAMPLES + 'VRM1_Constraint_Twist_Sample/vrm/VRM1_Constraint_Twist_Sample.vrm', 'sha256': '12c2b97e95e700783a6a550dc0eee2d7880aeedccef9ae67bc4c5a2f0f2631a2', 'credit': 'VRM1_Constraint_Twist_Sample (c) 2022 pixiv Inc., VRM Public License 1.0',
                     'parts': [('Face', 2), ('Face', 3), ('Body', 0), ('Body', 4)], 'neck': 1.325, 'ears': (.45, .72), 'nose': (.61, .72)},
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


def exported(rows, p, ridge, check=True, **kw):
    """Loft, write a GLB, read it back. Returns vertices (y down), triangles and whether the file is a clean solid."""
    down = np.array([1, -1, 1])
    v, faces = loft(np.asarray(rows, float) * [-1, 1, 1, 1], p, ridge=None if ridge is None or not len(ridge) else np.asarray(ridge) * [-1, 1], **kw)
    with tempfile.TemporaryDirectory() as d:
        write_glb(Path(d) / 'head.glb', v, faces, 'head')
        v, tri = read_glb(Path(d) / 'head.glb')['head/0']
    return v * down, tri, is_clean(mesh_report(v, tri)) if check else None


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


def head(name, height=700):
    """Real head as triangles in pixels: x, y down from the crown, z front."""
    h = HEADS[name]
    if name == 'Willow cage':  # this repository's own hand-authored cage
        data = ROOT / 'scratch/willow/profile'
        v = np.array(json.loads((data / 'head-cage-vertices.json').read_text()))
        faces = json.loads((data / 'head-cage-topology.json').read_text())['faces']
        tri = np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])
    else:
        meshes, parts, n = read_glb(fetch(name)), [], 0
        for node, k in h['parts']:
            p, t = meshes[f'{node}/{k}']
            parts.append((p, t + n))
            n += len(p)
        v, tri = cut(np.vstack([p for p, _ in parts]), np.vstack([t for _, t in parts]), h['neck'])
    scale = height / np.ptp(v[:, 1])
    return np.stack([v[:, 0], v[:, 1].max() - v[:, 1], v[:, 2]], 1) * scale, tri


def head_study(name, height=700):
    v, tri = head(name, height)
    shape, at = (height + 500, 1100), (550, 250)  # one camera for reference and model; nothing is moved
    truth = {view: silhouette(v, tri, shape, *view, at) for view in LEVEL + RAISED}
    level = {yaw: truth[yaw, 0][250:250 + height] for yaw in (0, 45, 90)}
    h, k = HEADS[name], height if name != 'Willow cage' else 1
    span = lambda r: (r[0] * k, r[1] * k)
    if name == 'Willow cage':
        span = lambda r: tuple(np.array(r) * height / 390)
    ears = [span(h['ears'])] if 'ears' in h else []
    rows, ridge = rows_from_views(level[0], level[90], ears, [span(h['nose'])], 2, axis=shape[1] / 2)
    fitted, _ = squareness(rows, level[45], 45, ridge)
    ear_rows = [int(r + 250) for r in ears[0]] if ears else None
    out = []
    for p, why in ((1.0, 'ellipse'), (.82, "agent's habit"), (fitted, 'fitted on 45')):
        a = {'p': p, 'why': why, 'rows': len(rows)}
        a['sections'] = {str(y): distance(np.pad(ideal(rows, (height, shape[1]), y, p, ridge, 550), ((250, 250), (0, 0))), truth[y, e]) for y, e in LEVEL}
        for label, size in (('mesh', {}), ('fine_mesh', {'levels': 160, 'around': 192, 'check': False})):
            mv, mt, clean = exported(rows, p, ridge, **size)
            got = {view: silhouette(mv, mt, shape, *view, at) for view in truth}
            a[label] = {f'{y},{e}': distance(got[y, e], truth[y, e]) for y, e in truth}
            a[label + '_triangles'] = len(mt)
            if label == 'mesh':
                a['mesh_clean_glb'] = clean
            if label == 'mesh' and ear_rows:
                a['mesh_without_ear_rows'] = {f'{y},{e}': distance(got[y, e], truth[y, e], ear_rows) for y, e in truth if e == 0}
        out.append(a)
    return {'head': name, 'triangles': len(tri), 'arms': out}


def average(scores, views):
    return float(np.mean([scores[v if isinstance(v, str) else f'{v[0]},{v[1]}']['mean'] for v in views]))


def study():
    return {'sheet': sheet_study(), 'heads': [head_study(name) for name in HEADS]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    result = study()
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + '\n')
    for r in result['sheet']:
        print(f"{r['arm']:26}{r['rows']:3} rows  clean {r['clean_glb']}  " + '  '.join(f"{k}: {r['sections'][k]['mean']:.2f} -> mesh {r['mesh'][k]['mean']:.2f}" for k in r['mesh']))
    held = [v for v in LEVEL if v not in USED]
    for h in result['heads']:
        for a in h['arms']:
            row = [average(a['mesh'], USED), average(a['sections'], [str(y) for y, _ in held]), average(a['mesh'], held), average(a['fine_mesh'], held), average(a['mesh'], RAISED), average(a['fine_mesh'], RAISED)]
            print(f"{h['head']:13} p={a['p']:<5}{a['why']:14} used {row[0]:.2f} | held level: sections {row[1]:.2f} mesh {row[2]:.2f} fine {row[3]:.2f} | raised: mesh {row[4]:.2f} fine {row[5]:.2f} | clean {a['mesh_clean_glb']}"
                  + (f" | held level without ears {average(a['mesh_without_ear_rows'], held):.2f}" if 'mesh_without_ear_rows' in a else ''))
