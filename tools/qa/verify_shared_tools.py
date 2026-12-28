"""Do the shared tools in base/ give the numbers of the experiments they were taken from?

    python tools/qa/verify_shared_tools.py                 # what this repository can show by itself, a few seconds
    python tools/qa/verify_shared_tools.py --data FOLDER   # plus the checks that need model files kept outside Git

Archived experiments keep their own code, because their manifests pin every byte. So the copies stay, and this script runs
copy and shared version on the same input instead. It only reads. Exit code 1 when a number differs.

FOLDER holds, each checked by SHA-256 where the experiment recorded one:
  willow-head.glb, NN-stock-mask.png (eight) and cameras.json   Q9/e4, its assets and output folder
  generic.glb, personal.glb                                      Q4/e4
"""
import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / 'researches'
sys.path[:0] = [str(ROOT / 'base' / 'qa'), str(ROOT / 'base' / 'fit'), str(RESEARCH / 'Q7' / 'e1')]
import guidance_maps  # noqa: E402
import normal_integration  # noqa: E402
from morph_sweep import sweep  # noqa: E402
from posed_glb import PosedGLB, join  # noqa: E402
from render_views import Camera, draw, raster  # noqa: E402

failed = []


def say(ok, text):
    print(('same     ' if ok else 'DIFFERS  ') + text)
    if not ok:
        failed.append(text)


def archived(path, names, **given):
    """Only these functions of an archived script, without running the script."""
    tree = ast.parse((RESEARCH / path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(tree.body) != len(names):
        raise ValueError(f'{path} has no {names}')
    space = {'np': np, 'math': math, 'ndimage': ndi, 'Image': Image, **given}
    exec(compile(tree, path, 'exec'), space)
    return [space[n] for n in names]


def willow_cage():
    """The hand-made Willow head cage of this repository in metres, y up."""
    data = ROOT / 'tasks/willow/profile'
    v = np.array(json.loads((data / 'head-cage-vertices.json').read_text()), float)
    faces = json.loads((data / 'head-cage-topology.json').read_text())['faces']
    return v, np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])


def picture_makers():
    """Five of the 17 hand-written rasterizers against render_views on one real head."""
    P, F = willow_cage()
    middle, W = (P.min(0) + P.max(0)) / 2, 320
    span = np.ptp(P, axis=0).max() * 1.2
    s = W / span
    for yaw in (0, 40, 90):
        cam = Camera(middle, span, yaw, 0, (W, W))
        near, right = cam.axes[2], cam.axes[0]
        both, one = (raster(cam(P), F, (W, W), sided) for sided in (False, True))
        cards = {'yaw': yaw, 'target': middle, 'scale': s, 'W': W, 'R': cam.axes, 'A': np.stack([s * right, -s * cam.axes[1]])}
        cards['off'] = np.full(2, W / 2) - cards['A'] @ middle
        made = {}
        f, _ = archived('Q2/e4/run_actual.py', ['raster', 'project'])
        got = f(P, F, cards)
        made['Q2/e4, both sides'] = (got['mask'], got['depth'], both)
        f, _ = archived('Q2/e5/raster_common.py', ['raster', 'project'])
        got = f(P, F, cards)
        made['Q2/e5, front side'] = (got['mask'], got['depth'], one)
        f, = archived('Q2/e9/prepare.py', ['raster'], CFG={'part_ids': [1]})
        cam9 = {'size': W, 'scale': s, 'R': cam.axes.tolist()}
        got = f(P, F, np.zeros((*F.shape, 3)), np.ones(len(F), int), middle, cam9)
        made['Q2/e9, front side'] = (got[0], got[4], one)
        f, _, _ = archived('Q9/e1/evaluate.py', ['raster', 'proj', 'arr'])
        got, _ = f([{'vertices': P, 'indices': F}], yaw, middle, s, (W / 2, W / 2), (W, W))
        made['Q9/e1, both sides'] = (got >= 0, None, both)
        f, = archived('Q10/e2/experiment.py', ['raster'], NPIX=W)
        got = f([{'P': P, 'F': F, 'double': False}], 0, middle, span, yaw)
        made['Q10/e2, front side'] = (got[3], None, one)
        for name, (mask, depth, (hit, _, z)) in made.items():
            off = int((mask != (hit >= 0)).sum())
            on = mask & (hit >= 0)
            far = 0. if depth is None else float(np.abs(np.asarray(depth, float)[on] - z[on]).max())
            say(off == 0 and far < 1e-4, f'picture maker {name}, yaw {yaw}: {off} of {int(mask.sum())} pixels differ, depth by at most {far:.1e}')


def role_maps():
    """Q2/e12: the raw numbers of nine normal and nine depth panels."""
    roles, worst = json.loads((RESEARCH / 'Q2/e12/role-map-preflight/results/result.json').read_text())['roles'], 0.
    count, flips = 0, 0
    for role, record in roles.items():
        folder = ROOT / 'tasks' / role / 'inputs/views/head-bald'
        panel = lambda name, i: (lambda im: np.array(im.crop((i * im.width // 3, 0, (i + 1) * im.width // 3, im.height))))(Image.open(folder / name).convert('RGB'))
        for i, view in enumerate(record['views']):
            n = np.array(Image.open(folder / f"normal-map-f{view['frame']:03d}.png").convert('RGB')) if role == 'manju' else panel('normal-map-three-view.png', i)
            a, b, x, y = guidance_maps.normal_map(n, True), guidance_maps.depth_map(panel('depth-map-three-view.png', i)), view['normal_raw'], view['depth_raw']
            pairs = [(a['pixels'], x['native_pixels']), (a['length_within_25pct'], x['unit_075_125_fraction']), (a['length_within_10pct'], x['unit_090_110_fraction']),
                     (a['length_median'], x['norm_median']), (a['faces_viewer'], x['positive_z_fraction']), (b['pixels'], y['native_pixels']),
                     (b['grey'], y['gray_channel_maxspread_2_fraction']), (b['near_white'], y['near_white_fraction']), (b['near_black'], y['far_black_fraction'])]
            worst = max(worst, *(abs(p - q) for p, q in pairs))
            count += len(pairs)
            green_down = n.copy()
            green_down[..., 1] = np.where(n.max(2) > 24, 255 - n[..., 1], 0)
            flips += not a['problems'] and not b['problems'] and any('green' in p for p in guidance_maps.normal_map(green_down, True)['problems'])
    say(count == 81 and worst < 1e-12, f'guidance maps, Q2/e12: {count} recorded numbers, largest difference {worst:.1e}')
    say(flips == 9, f'guidance maps: {flips} of 9 real maps pass as they are and are caught with green turned over')


def revisions():
    """Q7/e1 now takes its outline functions from panel_check."""
    import score_revisions
    say(score_revisions.run() == json.loads((RESEARCH / 'Q7/e1/result.json').read_text()), 'panel_check, Q7/e1: all numbers of nine revisions of Willow')


def exact_normals(P, F, owner, yaws, W):
    """Camera, mask, part labels and true normals as Q2/e9 stores them, and the true depth in pixels, per level view."""
    middle, span = (P.min(0) + P.max(0)) / 2, np.linalg.norm(np.ptp(P, axis=0)) * 1.02
    flat = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-30)
    out = []
    for yaw in yaws:
        cam = Camera(middle, span, yaw, 0, (W, W))
        hit, _, near = raster(cam(P), F, (W, W), True)
        n = np.where((hit >= 0)[..., None], flat[hit] @ cam.axes.T, 0).astype(np.float32)
        label = np.where(hit >= 0, 1 if owner is None else owner[hit] + 1, 0).astype(np.uint8)
        out.append(({'R': cam.axes.tolist(), 'size': W, 'scale': W / span}, {'mask': hit >= 0, 'labels': label, 'geom_normal': n}, np.where(hit >= 0, near * W / span, np.nan)))
    return out


def normals():
    """Q2/e9 fit.py and normal_integration on three views of the real Willow cage."""
    cfg = json.loads((RESEARCH / 'Q2/e9/config.json').read_text())
    from scipy import sparse
    from scipy.sparse import csgraph
    from scipy.sparse.linalg import spsolve
    import time
    old_limits, old = archived('Q2/e9/fit.py', ['intervals', 'integrate'], CFG=cfg, sparse=sparse, csgraph=csgraph, spsolve=spsolve, time=time)
    W = 240
    seen = [(c, o) for c, o, _ in exact_normals(*willow_cage(), None, (0, 45, -45), W)]
    for k, yaw in enumerate((0, 45, -45)):
        o = seen[k][1]
        Y, X, lo, hi, _ = old_limits(seen, k)
        valid = np.zeros((W, W), bool)
        valid[Y, X] = True
        z, piece, _ = old(valid, o['geom_normal'], o['labels'], Y, X, lo, hi, True)
        low, high = normal_integration.outline_limits([(c['R'], v['mask']) for c, v in seen], k)
        depth, region, _ = normal_integration.integrate(o['mask'], o['geom_normal'], o['labels'], low, high)
        ok = all(np.array_equal(a[Y, X], b) for a, b in ((low, lo), (high, hi), (depth, z), (region, piece))) and int((region >= 0).sum()) == len(Y)
        say(ok, f'normal integration, Q2/e9 code, yaw {yaw}: limits, depth and regions of {len(Y)} pixels, bit for bit')


def fetch(folder, name, sha256=None):
    path = folder / name
    if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f'{path} is not the file the experiment used')
    return path


def browser(folder):
    """Q9/e4: ordinary Three.js pictures of a Willow head from eight cameras. Its own limits: overlap .98, outlines 1.5 px."""
    record = json.loads((RESEARCH / 'Q9/e4/result.json').read_text())
    config = json.loads((RESEARCH / 'Q9/e4/config.json').read_text())
    parts = PosedGLB(fetch(folder, 'willow-head.glb', config['input']['headSha256'])).parts()
    c, low, far = config['camera'], 1., 0.
    cameras = json.loads((folder / 'cameras.json').read_text())
    if [(v['yaw'], v['pitch']) for v in cameras] != [(r['camera']['yaw'], r['camera']['pitch']) for r in record['rows']] or len(cameras) != 8:
        raise ValueError('cameras.json is not the camera list of Q9/e4')
    for i, cam in enumerate(cameras):
        mine = draw(parts, Camera(cam['target'], c['orthoHeightReference'], cam['yaw'], cam['pitch'], (c['height'], c['width']), c['distance']), ())['mask']
        real = np.asarray(Image.open(folder / f'{i:02d}-stock-mask.png').convert('L')) > 127
        if real.sum() != record['rows'][i]['stockPixels']:
            raise ValueError(f'{i:02d}-stock-mask.png is not the picture Q9/e4 measured')
        edge = lambda m: m & ~ndi.binary_erosion(m)
        d = np.r_[ndi.distance_transform_edt(~edge(mine))[edge(real)], ndi.distance_transform_edt(~edge(real))[edge(mine)]]
        low, far = min(low, (mine & real).sum() / (mine | real).sum()), max(far, np.percentile(d, 95))
    say(low >= config['geometryGate']['minIoU'] and far <= config['geometryGate']['maxBidirectionalContourP95Px'],
        f"render_views against Three.js, Q9/e4: overlap at least {low:.4f}, outlines within {far:g} px (Three-Live had {min(r['fixedIoU'] for r in record['rows']):.4f} and 1 px)")


def hidden_parts(folder):
    """Why normal_integration wants its own label for a part that hides another: whole Willow head, 320 px, exact normals.

    Scored is the mean depth error over every pixel of the figure that gets a depth. The better labels are cut where the TRUE
    depth of neighbours jumps by more than 6 px, so the second number is the best case and not what hand-drawn labels reach.
    """
    config = json.loads((RESEARCH / 'Q9/e4/config.json').read_text())
    views = exact_normals(*join(PosedGLB(fetch(folder, 'willow-head.glb', config['input']['headSha256'])).parts()), (0, 45, -45), 320)
    for k, yaw, want in ((0, 0, (18.3, 43.7, 4.8)), (1, 45, (15.8, 3.9, 2.2))):
        cam, o, true = views[k]
        low, high = normal_integration.outline_limits([(c['R'], v['mask']) for c, v, _ in views], k)
        jump = np.zeros_like(o['mask'])
        jump[:-1] |= np.abs(np.diff(true, axis=0)) > 6
        jump[:, :-1] |= np.abs(np.diff(true, axis=1)) > 6
        cut = o['labels'].astype(int) * 1000 + ndi.label(o['mask'] & ~jump)[0]
        got = [normal_integration.integrate(o['mask'], o['geom_normal'], label, low, high) for label in (o['labels'], cut)]
        on = got[0][1] >= 0
        have = [round(float(np.nanmean(np.abs(d - true)[on])) * 1000 / cam['scale'], 1) for d in (high, got[0][0], got[1][0])]
        say(max(abs(a - b) for a, b in zip(have, want)) <= .2, f'normal integration, whole Willow head, yaw {yaw}: mean depth error {have[0]} mm from outlines, '
            f'{have[1]} with one label per part, {have[2]} with labels also cut where one surface hides another')
        for name, (d, _, info) in zip(('per part', 'also cut'), got):
            fit = normal_integration.outline_support([(c['R'], v['mask']) for c, v, _ in views], k, d)
            print(f"         labels {name}: of {info['pixels']} pixels {info['pixels_outside_limits']} lie outside their limits, {fit['outside_another_outline']} outside another outline, {fit['limits_with_a_gap']} have limits with a gap")


def brows(folder):
    """Q4/e4: new crossings of the moving brows with the face on the way up, for nine expressions."""
    want = json.loads((RESEARCH / 'Q4/e4/results/aggregate.json').read_text())
    for arm in ('generic', 'personal'):
        w = want['arms'][arm]
        model = PosedGLB(fetch(folder, f'{arm}.glb', w['actualGLBSHA']))
        face, rest, rows = model.nodes[196]['name'], [], []
        clips = [c['name'] for c in model.doc['animations'] if c['name'].startswith('Q4e4_')]
        if len(clips) != 9:
            raise ValueError(f'{arm}.glb should hold nine Q4/e4 clips')
        for clip in clips:
            poses = [model.parts(hide=['Hair', 'Temporal_roots'], clip=clip, time=q / 2) for q in np.linspace(0, 1, 9)]
            for node in (57, 56):
                got = sweep(poses, [model.nodes[node]['name']])['steps']
                rest.append(got[0]['crossings'])
                rows += [[sum(len(v) for k, v in s['new_pairs'].items() if (face in k) == on) for on in (True, False)] for s in got[1:]]
        have = [rest[:2], sum(r[0] > 0 for r in rows), len(rows), max(r[0] for r in rows), max(r[1] for r in rows)]
        say(have == [want['oldFacePairs'], w['newFaceCrossRows'], w['nonzeroRisingPathEyeRows'], w['maxNewFacePairs'], w['maxNewNonFacePairs']],
            f'morph_sweep, Q4/e4 {arm}: at rest {have[0]}, {have[1]} of {have[2]} steps with new face crossings, at most {have[3]} with the face and {have[4]} elsewhere')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', type=Path, help='folder with the model files that are not in Git')
    a = ap.parse_args()
    for step in (picture_makers, role_maps, revisions, normals):
        step()
    for step, need in ((browser, 'willow-head.glb'), (hidden_parts, 'willow-head.glb'), (brows, 'generic.glb')):
        if a.data and (a.data / need).is_file():
            step(a.data)
        else:
            print(f'not run  {step.__name__}: needs {need} in --data')
    print(f'{len(failed)} differences')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
