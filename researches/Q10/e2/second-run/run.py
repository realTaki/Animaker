"""Two-tone shading of two real heads with five kinds of normals.

    npm run willow:export && npm run manju:export
    python researches/Q10/e2/second-run/run.py --blind DIR     # unlabelled pictures for the judge, key kept apart
    python researches/Q10/e2/second-run/run.py                 # all measures, writes result.json and comparison.png
"""
import argparse
import json
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'researches/Q10/e3'))
from scene import Camera, File, blend, join, raster, unit, vertex_normals, weld

HEADS = {
    'Willow': {'file': 'dist/willow/willow-wardrobe.glb', 'node': 'Explicit low polygon head', 'chin': 1.473, 'nose': 1.546, 'ears': None,
               'face': ('Explicit low polygon head', 'White of eye', 'Iris', 'Pupil', 'Lower iris', 'Upper specular', 'Physical eyelid', 'Upper lid', 'Warm eyebrow', 'Mouth', 'Auricle', 'Inner ear')},
    'Manju': {'file': 'dist/manju/current/semantic-rig.glb', 'node': 'semantic_063_head', 'chin': .010, 'nose': .244, 'ears': (.33, .365, .17, .46),
              'face': tuple(f'semantic_{k:03}_' for k in [*range(6, 32), 63, 65, 66, *range(67, 75)])},
}
STEPS = (10, 30, 100, 300)
ARMS = ['1 geometric', '2 softNormals', '3 softNormals half', *(f'4 Laplacian x{s}' for s in STEPS), '5 softNormals, nose kept', 'floor: egg everywhere']
NOSE = 3 + len(STEPS)
YAWS = range(0, 360, 45)
AZIMUTHS, HEIGHTS = np.arange(0, 360, 5), (0, 30, 60)
SIZE = 360


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def light(azimuth, height):
    a, e = np.radians([azimuth, height])
    return np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def prepare(name):
    """All arms' normals, each written into a copy of the character's GLB and read back from it."""
    h = HEADS[name]
    file = File(ROOT / h['file'])
    node, _, part = next(p for p in file.parts() if p[1] == h['node'])
    v, tri = file.get(part['attributes']['POSITION']), file.triangles(part)
    place = weld(v)
    real = vertex_normals(v, tri, place)
    top, chin = v[:, 1].max(), h['chin']
    tall = top - chin
    ear = np.zeros(len(v)) if h['ears'] is None else ramp(h['ears'][0], h['ears'][1], np.abs(v[:, 0])) * (v[:, 1] > h['ears'][2]) * (v[:, 1] < h['ears'][3])
    skull = v[(v[:, 1] > chin) & (ear == 0)]
    center, radii = (skull.min(0) + skull.max(0)) / 2, np.ptp(skull, axis=0) / 2
    mask = ramp(chin - .02 * tall, chin + .05 * tall, v[:, 1]) * (1 - ear)
    near_nose = np.hypot(v[:, 0] / (.055 * tall), (v[:, 1] - h['nose'] - .02 * tall) / (.085 * tall))
    nose_free = mask * np.where(v[:, 2] > center[2], ramp(.7, 1.3, near_nose), 1)
    out = json.loads(subprocess.run(['node', HERE / 'arms.mjs'], check=True, capture_output=True, text=True, input=json.dumps(
        {'positions': v.tolist(), 'normals': real.tolist(), 'center': center.tolist(), 'radii': radii.tolist(), 'arms': [mask.tolist(), (mask / 2).tolist(), nose_free.tolist(), [1.] * len(v)]})).stdout)
    # Laplacian: every place takes the mean of itself and its neighbours, `steps` times.
    n = place.max() + 1
    e = np.unique(np.sort(np.vstack([place[tri[:, [k, (k + 1) % 3]]] for k in range(3)]), axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    link = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr() + diags(np.ones(n))
    link = diags(1 / np.asarray(link.sum(1)).ravel()) @ link
    flat = np.zeros((n, 3))
    flat[place] = real
    smooth = []
    for step in range(1, max(STEPS) + 1):
        flat = unit(link @ flat)
        if step in STEPS:
            smooth.append(unit(real * (1 - mask[:, None]) + flat[place] * mask[:, None]))
    arms, normals = [real, out[0], out[1], *smooth, out[2], out[3]], []
    for a in arms:
        copy = File(ROOT / h['file'])
        target = next(p for p in copy.parts() if p[1] == h['node'])[2]
        target['attributes']['NORMAL'] = copy.add(a)
        with tempfile.TemporaryDirectory() as d:
            copy.save(Path(d) / 'head.glb')
            back = File(Path(d) / 'head.glb')
            p = next(p for p in back.parts() if p[1] == h['node'])
            pos, nor = back.posed(p[0], p[2], back.world(), normals=True)
            normals.append(nor)
    turned = [float(np.degrees(np.arccos(np.clip((x * normals[0]).sum(1), -1, 1)))[mask > .5].mean()) for x in normals]
    return {'v': pos, 'tri': tri, 'normals': normals, 'mask': mask, 'center': center, 'tall': tall, 'chin': chin, 'nose': h['nose'], 'turned': turned, 'radii': radii}


def patches(area, least):
    """Sizes of connected areas that are large enough to see."""
    label, n = ndi.label(area, np.ones((3, 3)))
    if not n:
        return np.array([], int), label
    size = np.bincount(label.ravel())[1:]
    return size[size >= least], label


def one(job):
    name, arm, yaw = job
    d = CACHE[name]
    unit_px = SIZE / 1.45  # head height in pixels
    cam = Camera([d['center'][0], d['chin'] + d['tall'] * .42, d['center'][2]], d['tall'] * 1.45, yaw, 0, (SIZE, SIZE))
    hit, bary, _ = raster(cam(d['v']), d['tri'], cam.size)
    n = blend(d['normals'][arm], d['tri'], hit, bary)
    face = (hit >= 0) & (blend(d['mask'][:, None], d['tri'], hit, bary)[..., 0] > .5)
    least = (unit_px * .01) ** 2
    pos = blend(d['v'], d['tri'], hit, bary)
    rows = []
    for height in HEIGHTS:
        before = None
        for azimuth in [*AZIMUTHS, AZIMUTHS[0]]:
            lit = n @ light(azimuth, height) > 0
            dark_sizes, bright_sizes = patches(face & ~lit, least)[0], patches(face & lit, least)[0]
            across, down = face[:, 1:] & face[:, :-1], face[1:] & face[:-1]
            sx, sy = across & (lit[:, 1:] != lit[:, :-1]), down & (lit[1:] != lit[:-1])
            edge = np.zeros_like(lit)
            edge[:, 1:] |= sx
            edge[1:] |= sy
            row = {'height': height, 'azimuth': int(azimuth), 'patches': len(dark_sizes), 'stray': max(0, len(dark_sizes) - 1) + max(0, len(bright_sizes) - 1),
                   'border': float((sx.sum() + sy.sum()) * np.pi / 4 / unit_px * 100)}
            if before is not None:
                moved = (lit != before[0]) & face
                size, label = patches(moved, least)
                if len(size) and before[1].any():
                    keep = np.isin(label, 1 + np.flatnonzero(np.bincount(label.ravel())[1:] >= least))
                    row['jump'] = float(ndi.distance_transform_edt(~before[1])[keep].max() / unit_px * 100)
                else:
                    row['jump'] = 0.
            before = lit, edge
            if yaw == 0 and abs((azimuth + 180) % 360 - 180) in range(5, 91):
                side = 1 if (azimuth % 360) < 180 else -1  # the light comes from +x
                x, y = pos[..., 0] * side / d['tall'], (pos[..., 1] - d['nose']) / d['tall']
                rowy = face & (y > -.045) & (y < .10)
                beyond = (rowy & (x < -.075) & (x > -.095) & lit).any(1)
                row['nose'] = int((rowy & (x < 0) & (x > -.07) & ~lit & beyond[:, None]).sum() >= least)
            if yaw in (0, 45, 315) and height and abs((azimuth + 180) % 360 - 180) <= 45:
                under = (hit >= 0) & (pos[..., 1] < d['chin'] + .01 * d['tall']) & (pos[..., 1] > d['chin'] - .15 * d['tall'])
                row['jaw'] = float((under & ~lit).sum() / under.sum())
            rows.append(row)
        rows[-1 - len(AZIMUTHS)]['jump'] = rows[-1]['jump']  # the last round-trip step belongs to the first direction
        rows.pop()
    return name, arm, yaw, rows


def colour(name, normal, yaw, at, size=420):
    """Two-tone picture with eyes and mouth, no hair, from the character's own material colours."""
    h, d = HEADS[name], CACHE[name]
    file = File(ROOT / h['file'])
    world, found, tint, normals = file.world(), [], [], []
    for n, label, p in file.parts(lambda s: s.startswith(h['face'])):
        v, nr = file.posed(n, p, world, normals=True)
        found.append((v, file.triangles(p)))
        c = file.doc['materials'][p['material']].get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])[:3]
        skin = label == h['node'] or 'Auricle' in label
        if skin:
            c = (.93, .72, .60)
        v_c = np.tile(c, (len(v), 1))
        if not skin and 'COLOR_0' in p['attributes']:
            v_c = v_c * file.get(p['attributes']['COLOR_0'])[:, :3]
        tint.append(np.c_[v_c, np.full(len(v), skin)])
        normals.append(normal if label == h['node'] else nr)
    v, tri, _ = join(found)
    cam = Camera([d['center'][0], d['chin'] + d['tall'] * .42, d['center'][2]], d['tall'] * 1.45, yaw, 0, (size * 2, size * 2))
    hit, bary, _ = raster(cam(v), tri, cam.size)
    c, n = blend(np.vstack(tint), tri, hit, bary), blend(np.vstack(normals), tri, hit, bary)
    lit = n @ light(*at) > 0
    c = np.where((c[..., 3:] > .5) & ~lit[..., None], c[..., :3] * [.66, .52, .58], c[..., :3])
    c = np.where(hit[..., None] >= 0, np.clip(c, 0, 1) ** (1 / 2.2), .96)
    return Image.fromarray((c * 255).astype('u1')).resize((size, size), Image.LANCZOS)


def label(im, text, size=17):
    ImageDraw.Draw(im).text((8, 5), text, fill=(20, 20, 20), font=ImageFont.load_default(size))
    return im


SCENES = [(name, yaw, at) for name in HEADS for yaw, at in ((0, (40, 30)), (45, (100, 30)), (315, (30, 60)), (0, (70, 0)))]


def blind(out):
    """Five arms per scene in shuffled order. For arm 4 the step count that turns the normals about as far as arm 2 is shown."""
    out.mkdir(parents=True, exist_ok=True)
    rng, key = np.random.default_rng(), []
    for k, (name, yaw, at) in enumerate(SCENES):
        d = CACHE[name]
        four = min(range(3, 3 + len(STEPS)), key=lambda a: abs(d['turned'][a] - d['turned'][1]))
        order = [int(a) for a in rng.permutation([0, 1, 2, four, NOSE])]
        Image.fromarray(np.hstack([np.asarray(label(colour(name, d['normals'][a], yaw, at), 'ABCDE'[i])) for i, a in enumerate(order)])).save(out / f'{k}.png')
        key.append({'scene': k, 'order': [ARMS[a] for a in order]})
    (out / 'key.json').write_text(json.dumps(key))


def mean(rows, what):
    x = [r[what] for r in rows if what in r]
    return float(np.mean(x))


def study():
    with Pool(4) as pool:
        got = pool.map(one, [(n, a, y) for n in HEADS for a in range(len(ARMS)) for y in YAWS], chunksize=4)
    out = {'pictures_per_arm': len(YAWS) * len(AZIMUTHS) * len(HEIGHTS), 'heads': []}
    for name in HEADS:
        arms = []
        for a, arm in enumerate(ARMS):
            rows = [r for n, b, _, rs in got if n == name and b == a for r in rs]
            jumps = np.array([r['jump'] for r in rows])
            stray = np.array([r['stray'] for r in rows])
            nose = [r['nose'] for r in rows if 'nose' in r]
            arms.append({'arm': arm, 'normals_turned_degrees': round(CACHE[name]['turned'][a], 1), 'dark_patches_mean': round(mean(rows, 'patches'), 3), 'stray_mean': round(float(stray.mean()), 3), 'stray_worst': int(stray.max()),
                         'clean_pictures_percent': round(float((stray == 0).mean() * 100), 1), 'border_percent_of_head': round(mean(rows, 'border'), 1),
                         'jump_mean': round(float(jumps.mean()), 2), 'jump_p95': round(float(np.percentile(jumps, 95)), 2), 'jump_largest': round(float(jumps.max()), 2),
                         'nose_shadow_directions': int(sum(nose)), 'nose_directions_tested': len(nose), 'jaw_dark_share': round(mean(rows, 'jaw'), 3)})
        out['heads'].append({'head': name, 'egg_radii': np.round(CACHE[name]['radii'], 4).tolist(), 'arms': arms})
    return out


def verdict(result):
    rows = []
    for h in result['heads']:
        a = {x['arm']: x for x in h['arms']}
        one_, two = a['1 geometric'], a['2 softNormals']
        rivals = [x['arm'] for x in h['arms'] if x['arm'][0] == '4' and x['stray_mean'] <= two['stray_mean'] and x['jump_mean'] <= two['jump_mean'] and x['nose_shadow_directions'] >= two['nose_shadow_directions']]
        rows.append({'head': h['head'], 'fewer_stray': two['stray_mean'] < one_['stray_mean'], 'nose_shadow_somewhere': two['nose_shadow_directions'] > 0, 'arm_4_as_good_at': rivals})
    return {'heads': rows, 'holds': all(r['fewer_stray'] and r['nose_shadow_somewhere'] and not r['arm_4_as_good_at'] for r in rows)}


def figure(path):
    lines = []
    for name, yaw, at in (SCENES[0], SCENES[1], SCENES[4], SCENES[5]):
        d = CACHE[name]
        four = min(range(3, 3 + len(STEPS)), key=lambda a: abs(d['turned'][a] - d['turned'][1]))
        lines.append(np.hstack([np.asarray(label(colour(name, d['normals'][a], yaw, at, 330), ARMS[a], 15)) for a in (0, 1, 2, four, NOSE)]))
    Image.fromarray(np.vstack(lines)).save(path, optimize=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--blind', type=Path)
    ap.add_argument('--output', type=Path, default=HERE / 'result.json')
    args = ap.parse_args()
    CACHE = {n: prepare(n) for n in HEADS}
    if args.blind:
        blind(args.blind)
    else:
        r = study()
        r['verdict'] = verdict(r)
        places = {}
        for scene in json.loads((HERE / 'judge.json').read_text())['best_first']:
            for k, arm in enumerate(scene):
                places.setdefault(arm, []).append(k + 1)
        r['ai_judge_mean_place'] = {k: round(float(np.mean(x)), 2) for k, x in sorted(places.items())}
        args.output.write_text(json.dumps(r, indent=1) + '\n')
        figure(HERE / 'comparison.png')
        for h in r['heads']:
            print(h['head'])
            for a in h['arms']:
                print('  ', a)
        print(r['verdict'])
