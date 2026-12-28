"""Can somebody with a new character get a head with neck, eyes and mouth from the written steps alone, and how exact must the
numbers be that are read by eye?

    python researches/Q2/e17/run.py [--output FILE]

Five films, five pages of notes (notes/), one command each: base/fit/film_head.py. Pilot, Manju and Willow are familiar designs.
The other two films are newly rendered views of the same known VRM samples already studied in Q7/e2, Q7/e4 and Q2/e15.
Their true shape and angles are known; the notes for these new films were read before building them. The recorded JSON and
executed notebook are the original measurements, not an independent identity holdout or a rerun with later regression guards. Then every number in the notes of the two is made wrong on purpose,
and the ear rows and traced lines of all five. readers/ holds notes by agents that were given only the guide and the film.
About 20 minutes on four cores; needs the two samples of Q7/e2, downloaded once.
"""
import argparse
import copy
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('chin_and_neck', HERE.parent / 'e15/run.py')
neck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neck)
sys.path[:0] = [str(HERE), str(ROOT / 'base/fit'), str(ROOT / 'base/preview')]  # workers import this file again as `run`
import film_head  # noqa: E402

NEW, OWN = ('Seed-san', 'pixiv sample'), ('Pilot', 'Manju', 'Willow')
READERS = ('Manju', 'Willow')  # films of the readers
FRAMES, SIZE, ORIGIN = 181, (760, 760), (380, 60)
MORE = {'Seed-san': [('wear', 0)], 'pixiv sample': []}  # the part of the sample that holds the neck


# --- films of the two samples -----------------------------------------------------------------

def true_turn():
    """One turn with a slow start and uneven speed, like the films of Q1/e5."""
    t = np.arange(FRAMES) / (FRAMES - 1)
    return 360 * t - 14 * np.sin(2 * np.pi * t) - 9 * (np.sin(4 * np.pi * t + .6) - np.sin(.6))


def make_film(name, wobble=0):
    """Film of a sample; `wobble` bends every frame a little, as AI films do (RMS in % of the height, slowly drifting)."""
    notes = json.loads((HERE / 'notes' / f'{name}.json').read_text())
    path = (HERE / 'notes' / notes['film']).resolve()
    path = path.with_stem(path.stem + '-wobble') if wobble else path
    if path.is_file():
        return path
    path.parent.mkdir(exist_ok=True)
    points, colours = neck.colour.textured(name, MORE[name], 700)
    bend = ndi.gaussian_filter1d(np.random.default_rng(1).normal(size=(FRAMES, 2, 8, 9)), 6, axis=0, mode='wrap')
    bend *= wobble * 5 / bend.std()
    v, u = np.mgrid[:SIZE[0], :SIZE[1]].astype(np.float32)
    spare = path.with_suffix('.part.mp4')
    out = cv2.VideoWriter(str(spare), cv2.VideoWriter_fourcc(*'mp4v'), 24, SIZE[::-1])
    for i, yaw in enumerate(true_turn()):
        found, hit = neck.colour.nearest(points, yaw, 0, size=SIZE, origin=ORIGIN)
        im = cv2.GaussianBlur(np.where(hit[..., None], colours[found], 235).astype(np.uint8), (0, 0), .8)
        if wobble:
            du, dv = (cv2.resize(b.astype(np.float32), SIZE[::-1], interpolation=cv2.INTER_CUBIC) for b in bend[i])
            im = cv2.remap(im, u + du, v + dv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.write(im[:, :, ::-1].copy())
    out.release()
    spare.rename(path)
    return path


def truth(name):
    """Outer points of the sample down to the last neck row, in film pixels from the crown, without the ears."""
    v, tri, ears, _ = neck.whole(name)
    chin = neck.WHOLE[name][1]
    p = neck.outer_points(v, tri, neck.NECK[name][1] * neck.H - 3) * chin / 500
    turn = np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 2] - p[:, 2].mean()))
    ear = (p[:, 1] > (ears[0] - .02) * chin) & (p[:, 1] < (ears[1] + .02) * chin) & (turn > 45) & (turn < 140)
    return p[~ear], chin


def off_truth(model, name):
    """One-way nearest distance from sampled true points (ear region omitted) to the dense pre-opening carrier."""
    p, chin = truth(name)
    d = cKDTree(neck.colour.dense(model.mesh(300, 480)[0], 2)).query(p)[0] * 100 / chin
    return round(float(d.mean()), 2), round(float(d[p[:, 1] > .86 * chin].mean()), 2)


# --- one command per head ------------------------------------------------------------------------

def one(job):
    name, wobble = job
    film = make_film(name, wobble) if name in NEW else None
    notes = json.loads((HERE / 'notes' / f'{name}.json').read_text())
    if film:
        notes['film'] = str(film)
    film = film_head.Film(notes, HERE / 'notes')
    (HERE / 'heads').mkdir(exist_ok=True)
    path = HERE / 'heads' / (f'{name}, wobbling film.glb' if wobble else f'{name}.glb')
    report, more = film_head.build(notes, film, path)
    row = {'warnings': film_head.warnings(notes, film), **report}
    if name in NEW:
        off = np.abs((more['yaw'] - true_turn() + 180) % 360 - 180)[more['sure']]
        whole, low = off_truth(more['model'], name)
        row |= {'angle, mean degrees off': round(float(off.mean()), 2), 'surface, % of height off': whole, 'jaw and neck, % off': low}
    page = film_head.result_sheet(notes, film, path, more['yaw'], more['model'])
    return name, wobble, row, page


# --- wrong notes -------------------------------------------------------------------------------------

def wrong_notes(notes, tall):
    """{what is wrong: notes}. Sizes in % of the height from crown to chin."""
    out, p = {}, tall / 100

    def change(label, **more):
        n = copy.deepcopy(notes)
        for where, new in more.items():
            n[where].update(new)
        out[label] = n
    f, s = notes['front'], notes['side']
    for d in (-4, -2, 2, 4):
        change(f'chin row {abs(d)}% too {"high" if d < 0 else "low"}', front={'chin': f['chin'] + d * p})
    for d in (3, 6):
        change(f'ear ends {d}% too early', front={'ear': [f['ear'][0], f['ear'][1] - d * p]}, side={'ear': [s['ear'][0], s['ear'][1] - d * p]})
        change(f'ear starts {d}% too late', front={'ear': [f['ear'][0] + d * p, f['ear'][1]]}, side={'ear': [s['ear'][0] + d * p, s['ear'][1]]})
        change(f'ear range {d}% too long at both ends', front={'ear': [f['ear'][0] - d * p, f['ear'][1] + d * p]})
    middle = np.mean([q[0] for n in ('eye.R', 'eye.L') for q in f[n]])
    for d in (-2, 2):
        change(f'cheek line {abs(d)}% too far {"in" if d < 0 else "out"}', front={n: [[x + np.sign(x - middle) * d * p, y] for x, y in f[n]] for n in ('cheek.R', 'cheek.L') if n in f})
    n = copy.deepcopy(notes)
    n['front'] = {k: v for k, v in f.items() if 'cheek' not in k}
    out['no cheek line'] = n
    change('nose range 5% too short at both ends', side={'nose': [s['nose'][0] + 5 * p, s['nose'][1] - 5 * p]})
    change('nose range 5% too long at both ends', side={'nose': [s['nose'][0] - 5 * p, s['nose'][1] + 5 * p]})
    for d in (-2, 4, 8):
        change(f'neck rows {abs(d)}% too {"high" if d < 0 else "low"}', side={k: s[k] + d * p for k in ('throat', 'nape', 'cut')})
    for d in (4, 8):
        n = copy.deepcopy(notes)
        n['front']['frame'] += d
        out[f'front frame {d} frames late'] = n
    n = copy.deepcopy(notes)
    n['turn'] = [[a, -b] for a, b in n['turn']]
    out['turn in the wrong direction'] = n
    n = copy.deepcopy(notes)
    n['turn'][-1][1] = 330
    out['turn taken for 330 instead of 360 degrees'] = n
    return out


def disturbed(job):
    """Shape from wrong notes: distance from the truth, outline in the front view, whether a warning came, angle of the front frame."""
    name, label = job
    notes = json.loads((HERE / 'notes' / f'{name}.json').read_text())
    if name in NEW:
        notes['film'] = str(make_film(name))
    film = film_head.Film(notes, HERE / 'notes')
    if label:
        notes = wrong_notes(notes, film_head.height_of(notes, film))[label]
        film.turn, film.notes = np.array(notes['turn'], float), notes
    try:
        told = film_head.warnings(notes, film)
        model, yaw, *_ = film_head.shape(notes, film, *film_head.angles(notes, film))
        tall = film_head.height_of(json.loads((HERE / 'notes' / f'{name}.json').read_text()), film)
        front = np.ptp(np.array(film_head.outline(model.mesh(120, 180)[0], np.arange(.2, .95, .01) * tall, 0)), axis=0) * 50 / tall
        off = off_truth(model, name) if name in NEW else (None, None)
        return name, label, (*off, bool(told), round(float(yaw[film.at(notes['front']['frame'])]), 1), front)
    except ValueError as e:
        return name, label, str(e)


def traces(name):
    """How far the eye line moves when fewer points are traced, and where the mouth ends up when it is traced too high or too low.
    In % of the height."""
    notes = json.loads((HERE / 'notes' / f'{name}.json').read_text())
    film = film_head.Film(notes, HERE / 'notes')
    lines, rgb, _ = film_head.face_in(notes, film)
    H, eyes, mouth = film_head.height_of(notes, film), {}, {}
    for eye in ('eye.R', 'eye.L'):
        full = film_head.closed_curve(lines[eye], 360)
        for step in (2, 3, 4):
            less = lines[eye][::step]
            d = np.linalg.norm(film_head.closed_curve(less, 360)[:, None] - full, axis=2).min(1).max() * 100 / H
            eyes.setdefault(f'{len(less)} of {len(lines[eye])} points', []).append(round(float(d), 2))
    for d in (-3, -2, -1.5, -1, 1, 1.5, 2, 3):
        put, right = (film_head.on_ink(rgb, lines['mouth'] + [0, k * H / 100], .014 * H) for k in (d, 0))
        mouth[str(d)] = round(float(np.abs(put - right)[:, 1].mean() * 100 / H), 2)
    return {'eye line, largest distance': eyes, 'mouth line traced too low (minus: too high) by %, still off by %': mouth}


def reader(name):
    """Head from the notes of an agent that had only the guide, against the head from ours. Distances in % of the height."""
    made, heights = [], []
    for folder in ('notes', 'readers'):
        notes = json.loads((HERE / folder / f'{name}.json').read_text())
        film = film_head.Film(notes, HERE / folder)
        path = HERE / 'heads' / f'{name}, {folder}.glb'
        report, more = film_head.build(notes, film, path)
        made.append((notes, film, path, report, more)), heights.append(report['height in film pixels'])
    a, b = (neck.colour.dense(m[4]['model'].mesh(300, 480)[0], 2) / h for m, h in zip(made, heights))
    a, b = (p[p[:, 1] < .95] for p in (a, b))
    eyes = []
    for eye in ('eye.R', 'eye.L'):
        p, q = (film_head.closed_curve(m[4]['eyes'][eye] / h, 360) for m, h in zip(made, heights))
        eyes.append(cKDTree(p).query(q)[0].mean())
    notes, film, path, report, more = made[1]
    row = {'head to our head, mean': round(float((cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) * 50), 2),
           'eye lines apart, mean': round(float(np.mean(eyes)) * 100, 2), 'warnings': film_head.warnings(notes, film), **report}
    return name, row, film_head.result_sheet(notes, film, path, more['yaw'], more['model'])


def labels():
    notes = json.loads((HERE / 'notes' / f'{NEW[0]}.json').read_text())
    return ['', *wrong_notes(notes, 500)]


def run():
    with Pool(2) as pool:
        pool.starmap(make_film, [(n, w) for n in NEW for w in (0, .4)])
    with Pool(4) as pool:
        heads = pool.map(one, [*((n, 0) for n in NEW + OWN), *((n, .4) for n in NEW)], chunksize=1)
        jobs = [(n, k) for n in NEW for k in labels()] + [(n, k) for n in OWN for k in labels() if not k or 'ear ' in k or 'cheek' in k]
        errors = pool.map(disturbed, jobs, chunksize=1)
        lines = dict(zip(NEW + OWN, pool.map(traces, NEW + OWN, chunksize=1)))
        others = pool.map(reader, READERS, chunksize=1)
    result = {'heads': {n + (', wobbling film' if w else ''): r for n, w, r, _ in heads}, 'wrong notes': {}, 'traced lines': lines, 'readers with the guide alone': {n: r for n, r, _ in others}}
    fronts = {name: found[4] for name, label, found in errors if not label}
    for name, label, found in errors:
        if not isinstance(found, str):
            wide = found[4] - fronts[name]
            found = {'surface': found[0], 'jaw and neck': found[1], 'front width, largest change': round(float(wide[np.abs(wide).argmax()]), 2),
                     'warned': found[2], 'angle found for the front frame': found[3]}
        result['wrong notes'].setdefault(label or 'as read', {})[name] = found
    pages = {n + (', wobbling film' if w else ''): page for n, w, _, page in heads}
    return {**pages, **{n + ', reader': page for n, _, page in others}}, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    pages, result = run()
    text = json.dumps(result, indent=1, ensure_ascii=False) + '\n'
    args.output.write_text(text) if args.output else print(text)
