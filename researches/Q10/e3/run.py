"""Four kinds of ink line on two whole character heads.

    npm run willow:export && npm run manju:export
    python researches/Q10/e3/run.py        # a few minutes on four CPU cores; writes result.json and comparison.png
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'researches/Q10/e3'))
from scene import Camera, File, blend, join, raster, unit, weld  # noqa: E402

FOV, PIXELS, FINE, OUT = 30, 2, 2, 560  # lens, asked line width, oversampling, picture height in output pixels
SIZES = (400, 200, 80)  # head height in output pixels
YAWS = np.arange(16) * 22.5
ARMS = ['1 own normals', '2 outlineShell', '3 outlineShell, thin tips', '4 image space']
HEADS = {
    'Willow': {'file': 'dist/willow/willow-wardrobe.glb', 'skin': 'Explicit low polygon head', 'top': 1.80, 'chin': 1.473, 'center': [0, 1.62, -.01], 'bone': 'Head',
               'body': ('Shoulders and nape',),
               'hair': ('Cream crown', 'Inner scalp', 'Inner layered', 'Long side', 'Front cheek', 'Front drape', 'Back curling', 'Spring cowlick'),
               'eyes': ('White of eye', 'Physical eyelid', 'Upper lid', 'Warm eyebrow'), 'flat': ('Iris', 'Pupil', 'Lower iris', 'Upper specular'), 'lips': ('Mouth',), 'other': ('Auricle',),
               'drop': ('parting ink', 'strand ink', 'fringe ink', 'glint')},
    'Manju': {'file': 'dist/manju/current/semantic-rig.glb', 'skin': 'semantic_063_head', 'top': 1.02, 'chin': .010, 'center': [0, .5, -.02], 'bone': None,
              'body': (), 'hair': ('hair_',),
              'eyes': tuple(f'semantic_{k:03}_' for k in (6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 24, 25, 26, 27, 28, 29, 30, 31)), 'flat': tuple(f'semantic_{k:03}_' for k in (7, 8, 9, 10, 20, 21, 22, 23)),
              'lips': ('semantic_065', 'semantic_066'), 'other': (), 'drop': ('detail', 'shell', 'silhouette')},
}


def views(h):
    """Camera distance and the picture height it covers, for each head size."""
    tall = h['top'] - h['chin']
    return [{'distance': tall * OUT / s / (2 * np.tan(np.radians(FOV / 2))), 'span': tall * OUT / s, 'pixels': PIXELS, 'fov': FOV, 'height': OUT} for s in SIZES]


def kind_of(h, name):
    if any(k in name for k in h['drop']):
        return None
    return next((k for k in ('hair', 'eyes', 'flat', 'lips', 'other', 'body') if name.startswith(h[k])), 'skin' if name == h['skin'] else None)


def build(name, folder):
    """Write all shells into a copy of the character's own GLB."""
    h = HEADS[name]
    file = File(ROOT / h['file'])
    parts, tall = [], h['top'] - h['chin']
    for n, label, p in file.parts():
        kind = kind_of(h, label)
        if kind and kind not in ('flat',):
            v, nr, tri = file.get(p['attributes']['POSITION']), unit(file.get(p['attributes']['NORMAL'])), file.triangles(p)
            taper = np.ones(len(v))
            if kind == 'hair':
                far = np.linalg.norm(v - v[v[:, 1].argmin()], axis=1)
                taper = np.clip(far / (.15 * far.max()), .15, 1)
            parts.append((n, p, v, nr, tri, taper))
    done = json.loads(subprocess.run(['node', '--max-old-space-size=6000', HERE / 'arms.mjs'], check=True, capture_output=True, text=True, input=json.dumps(
        {'views': views(h), 'parts': [{'positions': v.tolist(), 'triangles': t.tolist(), 'taper': k.tolist()} for _, _, v, _, t, k in parts]})).stdout)
    tears = []
    for (n, p, v, nr, tri, _), shell in zip(parts, done['shells']):
        back = file.add(tri[:, [0, 2, 1]].ravel(), integer=True)
        place = weld(v)
        for d, width in enumerate(done['widths']):
            for arm, x in enumerate((v + nr * width, *map(np.array, shell[d]))):
                attributes = {k: a for k, a in p['attributes'].items() if k.startswith(('JOINTS', 'WEIGHTS'))} | {'POSITION': file.add(x)}
                file.doc['meshes'].append({'primitives': [{'attributes': attributes, 'indices': back}]})
                node = {k: a for k, a in file.nodes[n].items() if k in ('skin', 'translation', 'rotation', 'scale', 'matrix')} | {'mesh': len(file.doc['meshes']) - 1, 'name': f'INK/{arm}/{d}/{n}'}
                file.nodes.append(node)
                if n in file.parent:
                    file.nodes[file.parent[n]]['children'].append(len(file.nodes) - 1)
                else:
                    file.doc['scenes'][0]['nodes'].append(len(file.nodes) - 1)
                if d == 0:
                    lo, hi = np.full((place.max() + 1, 3), np.inf), np.full((place.max() + 1, 3), -np.inf)
                    np.minimum.at(lo, place, x), np.maximum.at(hi, place, x)
                    gap = np.linalg.norm(hi - lo, axis=1) / width
                    tears.append((arm, int((gap > .05).sum()), float(gap.max())))
    path = Path(folder) / f'{name}.glb'
    file.save(path)
    torn = [{'arm': ARMS[a], 'torn_places': sum(t[1] for t in tears if t[0] == a), 'widest_tear_in_ink_widths': round(max(t[2] for t in tears if t[0] == a), 3)} for a in range(3)]
    return path, torn, done['widths'], sum(len(p[4]) for p in parts)


def load(name, path, turned=False):
    """Everything a picture needs, read from the saved file and posed as a viewer would."""
    h = HEADS[name]
    file = File(path)
    turn = {}
    if turned:
        a, b = np.radians([30, 10])
        spin = np.eye(4)
        spin[:3, :3] = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        turn[file.id[h['bone']]] = lambda m: m @ spin
    world = file.world(turn)
    base, tint, split, spots, shells = [], [], [], {'eyes': [], 'lips': [], 'tips': []}, {}
    for n, label, p in file.parts():
        if label.startswith('INK/'):
            _, arm, d, source = label.split('/')
            shells.setdefault((int(arm), int(d)), []).append((int(source), file.posed(n, p, world), file.triangles(p)))
            continue
        kind = kind_of(h, label)
        if not kind:
            continue
        v, nr = file.posed(n, p, world, normals=True)
        base.append((v, file.triangles(p)))
        c = file.doc['materials'][p['material']].get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])[:3]
        c = {'skin': (.93, .72, .60), 'body': (.93, .72, .60), 'other': (.93, .72, .60), 'hair': (.80, .70, .52) if name == 'Willow' else (.23, .16, .22)}.get(kind, c)
        tint.append(np.tile(c, (len(v), 1)) * (file.get(p['attributes']['COLOR_0'])[:, :3] if kind == 'flat' and 'COLOR_0' in p['attributes'] else 1))
        if kind != 'flat':
            place = weld(file.get(p['attributes']['POSITION']))
            m = np.zeros((place.max() + 1, 3))
            np.add.at(m, place, nr)
            split.append(v[(np.bincount(place)[place] > 1) & ((unit(m)[place] * nr).sum(1) < np.cos(np.radians(5)))])
        if kind in ('eyes', 'lips'):
            spots[kind].append(v)
        if kind == 'hair':
            raw = file.get(p['attributes']['POSITION'])
            spots['tips'].append(v[[raw[:, 1].argmin()]])
    v, tri, _ = join(base)
    return {'v': v, 'tri': tri, 'tint': np.vstack(tint), 'split': np.vstack(split), 'spots': {k: np.vstack(x) for k, x in spots.items()},
            'shells': {k: join([(a, b) for _, a, b in x])[:2] for k, x in shells.items()}}


def draw(name, scene, yaw, d, arm):
    """Plain picture buffers, and the pixels that ink covers."""
    h, size = HEADS[name], (OUT * FINE, OUT * FINE)
    view = views(h)[d]
    cam = Camera(h['center'], view['span'], yaw, 0, size, view['distance'])
    if ('plain', yaw, d) not in scene:
        start = time.perf_counter()
        hit, bary, near = raster(cam(scene['v']), scene['tri'], size)
        seconds = time.perf_counter() - start
        depth = np.where(hit >= 0, cam.depth(np.where(hit >= 0, near, -1)), -np.inf)
        p = scene['v'][scene['tri']]
        face = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
        normal = np.where(hit[..., None] >= 0, face[hit], 0)
        normal *= np.where((normal @ cam.axes[2]) < 0, -1, 1)[..., None]
        scene['plain', yaw, d] = hit, bary, near, depth, normal, seconds
    hit, bary, near, depth, normal, seconds = scene['plain', yaw, d]
    tall = h['top'] - h['chin']
    start = time.perf_counter()
    if arm < 3:
        v, tri = scene['shells'][arm, d]
        got, _, z = raster(cam(v), tri, size, cull='back')
        ink = (got >= 0) & (z > np.where(hit >= 0, near, -np.inf))
        scene['hidden'] = (got >= 0) & ~ink
    else:
        ink = np.zeros(size, bool)
        for axis in (0, 1):
            a, b = [slice(None)] * 2, [slice(None)] * 2
            a[axis], b[axis] = slice(1, None), slice(None, -1)
            a, b = tuple(a), tuple(b)
            with np.errstate(invalid='ignore'):
                jump = np.abs(depth[a] - depth[b]) > .01 * tall
            jump |= ((hit[a] >= 0) & (hit[b] >= 0) & ((normal[a] * normal[b]).sum(-1) < np.cos(np.radians(50))))
            ink[a] |= jump
            ink[b] |= jump
        ink = ndi.binary_dilation(ink, iterations=FINE * PIXELS // 2 - 1) if FINE * PIXELS > 2 else ink
        scene['hidden'] = np.zeros(size, bool)
    return cam, hit, depth, ink, seconds, time.perf_counter() - start


def jumps(hit, depth, least):
    """Pixels on the near side of a depth jump, or on the model next to the background."""
    out = np.zeros(hit.shape, bool)
    for axis in (0, 1):
        for sign in (1, -1):
            other = np.roll(depth, sign, axis)
            with np.errstate(invalid='ignore'):
                out |= (hit >= 0) & (depth - other > least)
    out[[0, -1]] = out[:, [0, -1]] = False
    return out


def near_points(points, cam, depth, tall, radius):
    """Pixels within `radius` of visible points."""
    q = cam(points)
    x, y = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < depth.shape[1]) & (y < depth.shape[0])
    x, y, z = x[ok], y[ok], cam.depth(q[ok, 2])
    seen = z > depth[y, x] - .01 * tall
    m = np.ones(depth.shape, bool)
    m[y[seen], x[seen]] = False
    return ndi.distance_transform_edt(m) <= radius if (~m).any() else ~m


def one(job):
    name, pose, yaw, d = job
    scene, tall = SCENES[name, pose], HEADS[name]['top'] - HEADS[name]['chin']
    rows, zones = [], None
    for arm in range(4):
        cam, hit, depth, ink, plain_s, ink_s = draw(name, scene, yaw, d, arm)
        if zones is None:
            must, may = jumps(hit, depth, .02 * tall), jumps(hit, depth, .005 * tall)
            figure = hit >= 0
            contour = must & ndi.binary_dilation(~figure)
            far = ndi.distance_transform_edt(~may) > (PIXELS + 2) * FINE
            px = cam.scale
            zones = {k: near_points(p, cam, depth, tall, .04 * tall * px) for k, p in scene['spots'].items()}
            corner = near_points(scene['split'], cam, depth, tall, 3 * FINE)
            _, nearest = ndi.distance_transform_edt(~contour, return_indices=True)
        cover = ndi.distance_transform_edt(~ink) <= PIXELS * FINE
        # Added after the first run: is there ink behind the gap that a neighbouring part covers up?
        hidden = ndi.distance_transform_edt(~scene['hidden']) <= PIXELS * FINE if scene['hidden'].any() else scene['hidden']
        bare, eight = must & ~cover, np.ones((3, 3))
        label, n = ndi.label(bare, eight)
        sizes = np.bincount(label.ravel(), minlength=n + 1)[1:] if n else np.array([], int)
        long_ = 1 + np.flatnonzero(sizes >= 3 * FINE)
        at_corner = np.unique(label[corner & np.isin(label, long_)]) if len(long_) else []
        false = ink & far
        # Width: how far ink reaches out from the outer contour, at each contour pixel that has any.
        outside = ink & ~figure
        reach = np.zeros(hit.shape)
        yy, xx = np.nonzero(outside)
        cy, cx = nearest[0][yy, xx], nearest[1][yy, xx]
        np.maximum.at(reach, (cy, cx), np.hypot(yy - cy, xx - cx))
        wide = ndi.maximum_filter(reach, 3)[contour] / FINE  # a contour pixel in a notch borrows its neighbour's ink
        rows.append({'head': name, 'pose': pose, 'yaw': yaw, 'size': SIZES[d], 'arm': arm, 'outline': int(must.sum()), 'bare': int(bare.sum()), 'covered_up': int((bare & hidden).sum()), 'breaks': len(long_), 'corner_breaks': len(at_corner),
                     'ink': int(ink.sum()), 'false': int(false.sum()), **{f'false_{k}': int((false & z).sum()) for k, z in zones.items()},
                     'widths': np.percentile(wide, [10, 50, 90]).tolist() if len(wide) else None, 'plain_s': plain_s, 'ink_s': ink_s})
    scene.pop(('plain', yaw, d))
    return rows


def summary(rows, extra):
    out = []
    for name, pose, size in dict.fromkeys((r['head'], r['pose'], r['size']) for r in rows):
        for arm, label in enumerate(ARMS):
            r = [x for x in rows if (x['head'], x['pose'], x['size'], x['arm']) == (name, pose, size, arm)]
            total = {k: sum(x[k] for x in r) for k in ('outline', 'bare', 'covered_up', 'breaks', 'corner_breaks', 'ink', 'false', 'false_eyes', 'false_lips', 'false_tips')}
            w = np.mean([x['widths'] for x in r], axis=0)
            out.append({'head': name, 'pose': pose, 'head_pixels': size, 'arm': label, 'bare_outline_percent': round(100 * total['bare'] / total['outline'], 2), 'of_which_covered_by_a_neighbour_percent': round(100 * total['covered_up'] / max(1, total['bare']), 1), 'breaks_per_picture': round(total['breaks'] / len(r), 2),
                        'breaks_at_split_corners': total['corner_breaks'], 'false_ink_percent': round(100 * total['false'] / total['ink'], 2),
                        **{f'false_pixels_{k}': round(total[f'false_{k}'] / FINE ** 2 / len(r), 1) for k in ('eyes', 'lips', 'tips')},
                        'width_outside_p10_p50_p90': np.round(w, 2).tolist(), 'extra_triangles': extra[name] if arm < 3 else 0, 'draw_seconds_plain': round(float(np.mean([x['plain_s'] for x in r])), 2), 'draw_seconds_ink': round(float(np.mean([x['ink_s'] for x in r])), 2)})
    return out


def verdict(table):
    two = [r for r in table if r['arm'] == ARMS[1]]
    one_ = [r for r in table if r['arm'] == ARMS[0]]
    worse = [{'head': b['head'], 'pose': b['pose'], 'head_pixels': b['head_pixels'], 'where': k, 'arm_1': a[f'false_pixels_{k}'], 'arm_2': b[f'false_pixels_{k}']} for a, b in zip(one_, two) for k in ('eyes', 'lips', 'tips') if b[f'false_pixels_{k}'] > a[f'false_pixels_{k}']]
    breaks = sum(r['breaks_at_split_corners'] for r in two)
    return {'corner_breaks_arm_1': sum(r['breaks_at_split_corners'] for r in one_), 'corner_breaks_arm_2': breaks, 'more_false_ink_than_arm_1': worse, 'holds': not breaks and not worse}


def picture(name, scene, yaw, d, arm):
    cam, hit, depth, ink, *_ = draw(name, scene, yaw, d, arm)
    _, bary, _, _, normal, _ = scene['plain', yaw, d]
    c = blend(scene['tint'], scene['tri'], hit, bary)
    c = c * np.where(normal @ unit(np.array([.5, .6, .8])) > .15, 1, .72)[..., None]
    c = np.where(hit[..., None] >= 0, np.clip(c, 0, 1) ** (1 / 2.2), .96)
    c = np.where(ink[..., None], [.12, .05, .08], c)
    return Image.fromarray((c * 255).astype('u1')).resize((OUT, OUT), Image.BOX)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--output', type=Path, default=HERE / 'result.json')
    ap.add_argument('--pictures', action='store_true', help='only draw the comparison picture')
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        SCENES, torn, extra, widths = {}, {}, {}, {}
        for name in HEADS:
            path, torn[name], widths[name], extra[name] = build(name, folder)
            SCENES[name, 'rest'] = load(name, path)
            if HEADS[name]['bone']:
                SCENES[name, 'head turned'] = load(name, path, True)
        lines = []
        for name, pose, yaw in (('Willow', 'rest', 22.5), ('Willow', 'head turned', 337.5), ('Manju', 'rest', 22.5)):
            row = []
            for arm in range(4):
                im = picture(name, SCENES[name, pose], yaw, 0, arm).crop((60, 30, 500, 530))
                ImageDraw.Draw(im).text((8, 5), f'{ARMS[arm]}' + (', head turned' if pose != 'rest' else ''), fill=(20, 20, 20), font=ImageFont.load_default(17))
                row.append(np.asarray(im))
            SCENES[name, pose].pop(('plain', yaw, 0))
            lines.append(np.hstack(row))
        Image.fromarray(np.vstack(lines)).quantize(128).save(HERE / 'comparison.png', optimize=True)
        if not args.pictures:
            jobs = [(n, 'rest', y, d) for n in HEADS for d in range(3) for y in YAWS] + [('Willow', 'head turned', y, 1) for y in YAWS]
            with Pool(4) as pool:
                rows = [r for x in pool.map(one, jobs, chunksize=2) for r in x]
            table = summary(rows, extra)
            result = {'pictures_per_line': len(YAWS), 'ink_width_metres': widths, 'tears_in_the_file': torn, 'table': table, 'verdict': verdict(table)}
            args.output.write_text(json.dumps(result, indent=1) + '\n')
            print(json.dumps(torn))
            for r in table:
                print(list(r.values()))
            print(json.dumps(result['verdict'], indent=1))
