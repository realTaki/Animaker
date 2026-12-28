"""Why two runs of Q9/e3 disagree: swap one input at a time and measure every sheet both ways.

    python researches/Q9/e3/second-run/compare.py      # about one minute, writes compare.json

Written after both results were known, so it explains them and is no new test of the claim.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import run as mine
from run import GAP, PANELS, ROOT, Scene, crossed, error, node_tool, split, thin
from mesh_report import mesh_report
from scene import Camera, raster, unit

HERE = Path(__file__).resolve().parent
FIRST = ROOT / 'researches/Q9/e3/results'
ROLES = {'Pilot coat': ('pilot', .0036), 'Willow cape': ('willow', .0018)}


def load(name):
    return json.loads((FIRST / name).read_text())


def first_run_pixels(scene, panel, seen):
    """The first run's measure: outer edge of the visible panel alone, at its 7 or 8 checked rows per view, in its pixels."""
    v, t = panel
    rest = [(x, s) for _, _, _, x, s in scene.parts['body'] + scene.parts['rest']]
    low = min(x[:, 1].min() for x, _ in rest)
    high = max(x[:, 1].max() for x, _ in rest)
    scale = seen['figureHeightPx'] / (high - low)
    w, h = seen['imageSize']
    feet = np.mean([scene.bone[scene.file.id[n]][:3, 3] for n in ('foot_l', 'foot_r')], axis=0)
    sole = seen['views'][0]['soleY']
    centre = [feet[0], low + (sole - h / 2) / scale, feet[2]]
    out = []
    for view in seen['views']:
        cam = Camera(centre, h / scale, view['yaw'], 0, (h, w))
        key = 'first', view['yaw']
        if key not in scene.__dict__.setdefault('masks', {}):
            scene.masks[key] = np.max([raster(cam(x), s, cam.size)[2] for x, s in rest], axis=0)
        hit, _, near = raster(cam(v), t, cam.size)
        shown = (hit >= 0) & (near >= scene.masks[key])
        wrong = []
        for p in view['points']:
            if p['eligible']:
                x = np.flatnonzero(shown[int(round(p['y'] - view['soleY'] + sole))])
                edge = (x[-1] if view['edge'] == 'right' else x[0]) + view['ankleX'] - w / 2 if len(x) else None
                wrong.append(.1 * seen['figureHeightPx'] if edge is None else abs(edge - p['observedX']))
        out.append(wrong)
    return {'front': round(float(np.mean(out[0])), 2), 'side_and_back': round(float(np.mean(out[1] + out[2])), 2)}


def study(name):
    role, thickness = ROLES[name]
    scene = Scene(name)
    body_v = np.vstack([p[3] for p in scene.parts['body'] + scene.parts['rest']])
    low, high = body_v[:, 1].min(), body_v[:, 1].max()
    scene.hands = min(.45, float((.790 - low) / (high - low)))
    scene.range = mine.hem_range(scene)
    found = next(p for p in json.loads((HERE / 'result.json').read_text())['panels'] if p['panel'] == name)['found']
    first, seen = load('guide-receipt.json')['source'][role], load('source-observations.json')[role]
    # Both runs read the borders from the same hand-made panel. The first took its inner face at every row,
    # the second its outer face thinned to 3 mm.
    h, w = scene.grid.shape[:2]
    v = scene.file.get(scene.panel[2]['attributes']['POSITION'])
    order = np.arange(w * h)
    if name == 'Pilot coat':
        order[:2 * w] = [0, 1, *range(4, 2 * w, 2), 2, 3, *range(5, 2 * w, 2)]
    face = v[w * h + order].reshape(h, w, 3)
    face = (face[:, ::-1] if scene.c['front'] else face)[::-1]
    side = 1 if scene.c['side'] == 'l' else -1
    straight = [side, 0, 0]
    middle = (scene.grid[h // 2, 0] + scene.grid[h // 2, -1]) / 2
    ours = {'avoid': scene.capsules(), 'gap': GAP}
    theirs = {'avoid': [{k: c[k] for k in 'abr'} for c in first['avoid']], 'gap': .006}
    own_grid, first_grid = {}, {'across': first['nu'], 'down': first['nv'], 'thickness': thickness}
    lines, dense = [thin(scene.grid[:, 0]), thin(scene.grid[:, -1])], [face[:, 0], face[:, -1]]
    bow = {'bulge': found['bulge'], 'outward': found['outward']}
    flat = {'bulge': 0., 'outward': straight}

    def make(borders, options):
        a, b = borders
        got = node_tool([{'left': a.tolist(), 'right': b.tolist(), 'options': {'folds': 0, 'depth': 0., **options}}])[0]
        return np.array(got['vertices']), split(got['faces'])

    def from_front():
        """Bulge and direction found from the front picture only."""
        o = {'bulge': 0., 'outward': unit((middle * [1, 0, 1])[None])[0].tolist()}
        views = scene.c['views']

        def score(o):
            scene.c = {**scene.c, 'views': views[:1]}
            e = error(scene, make(lines, {**ours, **o}), mine.QUICK)['front']
            scene.c = {**scene.c, 'views': views}
            return e
        now = score(o)
        for step, swing in ((.05, 40), (.025, 20), (.0125, 10), (.006, 5)):
            better = True
            while better:
                better = False
                for db, da in ((step, 0), (-step, 0), (0, swing), (0, -swing)):
                    trial = {'bulge': o['bulge'] + db, 'outward': (mine.rotation(np.array([0, 1, 0.]), da) @ np.array(o['outward'])).tolist()}
                    if trial['bulge'] >= 0 and (s := score(trial)) < now - 1e-4:
                        now, o, better = s, trial, True
        return o
    front = from_front()
    # The two capsule sets differ in more than their radii. These keep the first run's axes and change only the radii of the limbs.
    ours_by_axis = dict(zip(('thigh_l', 'calf_l', 'thigh_r', 'calf_r', 'upperarm_l', 'lowerarm_l', 'upperarm_r', 'lowerarm_r'), (c['r'] for c in ours['avoid'][2:])))

    def thinner(*which):
        return {'gap': .006, 'avoid': [{**{k: c[k] for k in 'ab'}, 'r': min(c['r'], ours_by_axis.get(c['names'][0], .036)) if c['names'][0].startswith(which) else c['r']} for c in first['avoid']]}

    def scan(body):
        """Every bulge up to 30 cm in 13 directions: is there any setting that passes the registered limits, and is it clean?"""
        limit = float(np.mean(list(error(scene, scene.hand[:2], mine.QUICK).values()))) + .5
        start = unit((middle * [1, 0, 1])[None])[0]
        tried = [(float(x), k) for x in np.arange(0, .301, .025) for k in range(-120, 121, 20) if x or k == 0]
        a, b = (line.tolist() for line in lines)
        made = node_tool([{'left': a, 'right': b, 'options': {'folds': 0, 'depth': 0., **ours, 'bulge': x, 'outward': (mine.rotation(np.array([0, 1, 0.]), k) @ start).tolist()}} for x, k in tried])
        passed = []
        for (x, k), got in zip(tried, made):
            p = np.array(got['vertices']), split(got['faces'])
            e = float(np.mean(list(error(scene, p, mine.QUICK).values())))
            if e <= limit and not crossed(p, body):
                passed.append({'bulge': round(x, 3), 'turned_degrees': k, 'mean_percent': round(e, 2), 'self_crossings': mesh_report(*p)['selfCrossings']})
        return {'settings': len(tried), 'limit_percent': round(limit, 2), 'pass_outline_and_body': passed}
    arms = {
        'hand-made': scene.hand[:2],
        'first run: straight, its capsules': make(dense, {**first_grid, **theirs, **flat}),
        'first run, no capsules': make(dense, {**first_grid, **flat}),
        'first run, second-run capsules': make(dense, {**first_grid, **ours, **flat}),
        'first run, its axes, our limb radii': make(dense, {**first_grid, **thinner('thigh', 'calf', 'upperarm', 'lowerarm'), **flat}),
        'first run, its axes, our leg radii': make(dense, {**first_grid, **thinner('thigh', 'calf'), **flat}),
        'first run, its axes, our arm radii': make(dense, {**first_grid, **thinner('upperarm', 'lowerarm'), **flat}),
        'first run, searched bulge': make(dense, {**first_grid, **theirs, **bow}),
        'first run, second-run capsules and bulge': make(dense, {**first_grid, **ours, **bow}),
        'second run: searched bulge, its capsules': make(lines, {**own_grid, **ours, **bow}),
        'second run, straight': make(lines, {**own_grid, **ours, **flat}),
        'second run, first-run capsules': make(lines, {**own_grid, **theirs, **bow}),
        'second run, bulge from the front view only': make(lines, {**own_grid, **ours, **front}),
    }
    rows = {}
    def border_moved(borders, options):
        """How far `avoid` pushes the two border lines themselves, largest shift in mm."""
        across, down = options.get('across', 24), options.get('down', 20)
        with_, without = (make(borders, o)[0][:(across + 1) * (down + 1)].reshape(down + 1, across + 1, 3)[:, [0, -1]] for o in (options, {**options, 'avoid': []}))
        return round(float(np.linalg.norm(with_ - without, axis=2).max() * 1000), 1)
    moved = {'first run': border_moved(dense, {**first_grid, **theirs, **flat}), 'second run': border_moved(lines, {**own_grid, **ours, **bow})}

    body = [(p[3], p[4]) for p in scene.parts['body']]
    for arm, (v, t) in arms.items():
        e = error(scene, (v, t))
        rows[arm] = {'second_measure_percent': {**{k: round(x, 2) for k, x in e.items()}, 'side_and_back': round((e['side'] + e['back']) / 2, 2), 'mean': round(float(np.mean(list(e.values()))), 2)},
                     'first_measure_px': first_run_pixels(scene, (v, t), seen), 'self_crossings': mesh_report(v, t)['selfCrossings'], 'body_crossings_at_rest': crossed((v, t), body)}
    return {'panel': name, 'scan': scan(body), 'front_only_search': {'bulge': round(front['bulge'], 4), 'outward': np.round(front['outward'], 3).tolist()}, 'second_run_search': found,
            'borders_moved_by_avoid_mm': moved,
            'capsule_radius_m': {'first': [round(c['r'], 3) for c in theirs['avoid']], 'second': [round(c['r'], 3) for c in ours['avoid']]},
            'limit': {'first_measure_px': round(.005 * seen['figureHeightPx'], 3), 'second_measure_percent': .5}, 'arms': rows}


if __name__ == '__main__':
    with Pool(2) as pool:
        done = pool.map(study, ROLES)
    (HERE / 'compare.json').write_text(json.dumps(done, indent=1) + '\n')
    for p in done:
        print({k: x for k, x in p.items() if k != 'arms'})
        for a, r in p['arms'].items():
            print(f"{a:42}", r)
