"""Turn angles of an AI turntable film from the marks on the head, tested on known heads, then used as frozen cameras.

Known heads: films of two textured VRM samples that turn unevenly, clean and with AI-like errors. How well are the angles found,
and how good is a head computed with them? Own characters: angles for Pilot, Manju and Willow, then every head of Q7/e3 and Q7/e4
is fitted on the first half of the film and checked on the second half with nothing adjusted.

    python run.py --output result.json    (about eight minutes on four cores)
"""
import argparse
import importlib.util
import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('q10_e4', ROOT / 'researches/Q10/e4/run.py')
paint = sys.modules.setdefault('q10_e4', importlib.util.module_from_spec(spec))
if not hasattr(paint, 'textured'):
    spec.loader.exec_module(paint)
from outline_surface import HeadSurface, feature_smoothing, fit, outline_samples  # noqa: E402
from section_rows import extents, mask_extents  # noqa: E402
from turntable_angles import Turntable, follow  # noqa: E402

shape, drawn = paint.shape, paint.drawn
H, FRAMES, SIZE, ORIGIN = 500, 230, (560, 700), (350, 40)  # known heads: height, film length, picture, place of the axis and crown
EVERY = 5  # frames between two used for shape


def level(mask, crown, height):
    """Rows crown..crown + height of a mask."""
    m = np.zeros((height, mask.shape[1]), bool)
    part = mask[crown:crown + height]
    m[:len(part)] = part
    return m


def inside(mask, bottom):
    m = ndi.binary_erosion(mask, iterations=14)
    m[int(bottom):] = False
    return m


# --- known heads --------------------------------------------------------------------------

def true_turn():
    """One turn with a slow start and uneven speed, up to about 20 degrees away from an even turn."""
    t = np.arange(FRAMES) / (FRAMES - 1)
    return 360 * t - 14 * np.sin(2 * np.pi * t) - 9 * (np.sin(4 * np.pi * t + .6) - np.sin(.6))


def film_of(name, seed):
    """Film of a known head. seed 0 is clean; others bend every frame a little (slow drift, RMS .4% of height) and compress it."""
    points, colours = paint.textured(name)
    rng = np.random.default_rng(seed)
    bend = ndi.gaussian_filter1d(rng.normal(size=(FRAMES, 2, 8, 9)), 6, axis=0, mode='wrap')
    bend *= .004 * H / bend.std()
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]].astype(np.float32)
    pictures, masks = [], []
    for i, yaw in enumerate(true_turn()):
        found, hit = paint.nearest(points, yaw, 0, size=SIZE, origin=ORIGIN)
        im, hit = np.where(hit[..., None], colours[found], 235).astype(np.uint8), hit.astype(np.uint8)
        if seed:
            du, dv = (cv2.resize(b.astype(np.float32), SIZE[::-1], interpolation=cv2.INTER_CUBIC) for b in bend[i])
            im = cv2.remap(im, cols + du, rows + dv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hit = cv2.remap(hit, cols + du, rows + dv, cv2.INTER_NEAREST)
            im = cv2.imdecode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)
        pictures.append(cv2.GaussianBlur(im, (0, 0), .8))
        masks.append(hit > 0)
    return pictures, masks


def known_head(job):
    name, seed = job
    pictures, masks = film_of(name, seed)
    true = true_turn()
    found = Turntable(follow(pictures, [inside(m, ORIGIN[1] + .93 * H) for m in masks]), np.linspace(0, 360, FRAMES), SIZE[1] / 2)
    keys = [int(np.abs(true - t).argmin()) for t in (0, 90, 180, 270, 360)]
    even = np.interp(np.arange(FRAMES), keys, [0, 90, 180, 270, 360])
    sure = found.trusted()
    off = {'five key frames, even in between': even - true, 'marks': found.yaw - true}
    out = {'frames with marks': int(sure.sum()), 'angle': {k: {part: {'mean': round(float(np.abs(d[use]).mean()), 2), 'worst': round(float(np.abs(d[use]).max()), 2)} for part, use in (('frames with marks', sure), ('other frames', ~sure)) if use.any()} for k, d in off.items()}}
    # the head computed with each set of angles, always from the same outlines
    _, _, s, truth = shape.load(name)
    pick = np.arange(0, FRAMES, EVERY)
    samples = [outline_samples(level(masks[i], ORIGIN[1], H), 8, (ORIGIN[0], 0)) for i in pick]
    up, turn = feature_smoothing(s, shape.NOSE[name], (shape.SMOOTH['proper'], .02))
    keep = {'smooth_up': up, 'smooth_round': turn, 'skip': shape.is_ear(s, shape.EARS[name], 55, 135), 'care': shape.is_nose(s, shape.NOSE[name])}
    heads, turned = {}, {}
    for label, yaw, use, move in (('true angles', true, pick >= 0, 'slide'), ('five key frames, even in between', even, pick >= 0, 'slide'), ('key frames, then turned to fit the outline', even, pick >= 0, 'turn'),
                                  ('marks, trusted frames only', found.yaw, sure[pick], 'slide'), ('marks, then turned to fit the outline', found.yaw, pick >= 0, 'turn')):
        k = np.flatnonzero(use)
        r, end, _, _ = fit(s, s.ball(), [(yaw[pick[i]], 0) for i in k], [samples[i] for i in k], move=move, **keep)
        x = shape.score(name, s, r, truth)
        heads[label] = {'shape': round(x['shape'], 2), 'bands': round(x['bands'], 2), 'angle': round(float(np.abs(end - true[pick[k]]).mean()), 2)}
    return name, seed, {**out, 'head': heads}, {'true': true, 'even': even, 'marks': found.yaw, 'sure': sure, 'pictures': pictures[::29]}


# --- our own characters ---------------------------------------------------------------------

@lru_cache
def film(name):
    """All frames of the turn: pictures, masks of the figure in the whole picture, number of the first frame."""
    v = drawn.VIDEOS[name]
    a, b, c, d = v['box']
    first, last = v['keys'][0][0][0], v['keys'][-1][0][-1]
    clip, pictures, masks = cv2.VideoCapture(str(ROOT / v['file'])), [], []
    for i in range(last + 1):
        ok, im = clip.read()
        if not ok:
            raise ValueError(f"{v['file']} ends at frame {i}")
        if i >= first:
            im = im[b:d, a:c, ::-1].copy()
            paper = np.median(np.concatenate([im[:12].reshape(-1, 3), im[:, :6].reshape(-1, 3)]), 0)
            pictures.append(im)
            masks.append(ndi.binary_fill_holes(drawn.largest(np.abs(im - paper).max(2) > v['ink'])))
    return pictures, masks, first


def crown(mask):
    return int(np.flatnonzero(mask.sum(1) > 3)[0])


def angles(name):
    """Angles from marks. The first guess only says which way the head turns, and where Manju's film mirrors itself."""
    pictures, masks, first = film(name)
    n, height = len(pictures), drawn.VIDEOS[name]['cut']
    guess, cuts = np.linspace(0, -360 if name == 'Pilot' else 360, n), ()
    if name == 'Manju':
        cuts, f = (74 - first,), np.arange(n) + first
        guess = np.where(f < 74, -80 * f / 72, 72 + (f - 74) * 288 / 162)
    return Turntable(follow(pictures, [inside(m, crown(m) + .93 * height) for m in masks], cuts), guess, pictures[0].shape[1] / 2, cuts, height)


def placed(outline, masks, yaw, name, axis):
    """Slide of an outline for every angle: the axis column is given, only the place of the head on the axis is read off, from
    these frames. Two numbers for the whole film."""
    t = np.radians(yaw)
    slide = np.array([drawn.error(outline, m, name, a)[1] for m, a in zip(masks, yaw)])
    x, z = np.linalg.lstsq(np.c_[np.cos(t), -np.sin(t)], -slide - axis, rcond=None)[0]
    return lambda a: -(axis + x * np.cos(np.radians(a)) - z * np.sin(np.radians(a)))


def character(name):
    pictures, masks, first = film(name)
    v, table = drawn.VIDEOS[name], angles(name)
    frames, by_eye = drawn.sequence(name)
    height, sure, yaw = v['cut'], table.trusted(), table.yaw
    pick = frames - first
    half = len(frames) // 2 + 1  # the split of Q7/e4, made before these angles existed
    use, held = [i for i in range(half) if sure[pick[i]]], [i for i in range(half, len(frames)) if sure[pick[i]]]
    top = round(float(np.median([crown(masks[pick[i]]) for i in use])))
    cut = {i: level(masks[pick[i]], top, height) for i in use + held}
    known = {i: float(yaw[pick[i]]) for i in use + held}
    mine, turns = [cut[i] for i in use], [known[i] for i in use]

    def closest(angle):  # picture with the face to the left, from the fitting frames
        i = min(use, key=lambda i: abs(abs((known[i] + 180) % 360 - 180) - angle))
        return cut[i] if (known[i] + 180) % 360 > 180 or angle == 0 else cut[i][:, ::-1]
    rows, ridge, p = drawn.three(closest(0), closest(90), closest(45), name)

    def simple(y, a):
        return extents(rows, y, a, p, ridge)
    free = drawn.Free(name, height)
    q, _ = free.fit(free.start(rows, ridge, p), mine, turns, turn=False)
    ears = drawn.EARS[name]
    s = HeadSurface(height, float(np.mean(free.outline(q)(np.array([height * .3]), 90)) * -1))
    samples = [outline_samples(m, height // 62, (-drawn.error(free.outline(q), m, name, a)[1], 0)) for m, a in zip(mine, turns)]
    up, turn = feature_smoothing(s, drawn.NOSE[name], (shape.SMOOTH['proper'], .02))
    r, _, _, _ = fit(s, s.ball(), [(a, 0) for a in turns], samples, smooth_up=up, smooth_round=turn, skip=shape.is_ear(s, (ears[0] - .01, ears[1] + .01), 50, 135), care=shape.is_nose(s, drawn.NOSE[name]), move='slide')
    points, faces, _ = shape.exported(s, r)
    arms = {'three frames, rows (Q7/e3)': simple, 'half turn, rows (Q7/e3)': free.outline(q), 'half turn, one surface (Q7/e4)': shape.outline_of(s, r), 'the same, from its GLB': shape.of_mesh(points, faces)}
    out, shown = {}, None
    for label, outline in arms.items():
        slide, old = placed(outline, mine, turns, name, table.axis), shape.frozen_slide(outline, mine, [by_eye[i] for i in use], name)
        frozen = np.mean([shape.apart(outline, cut[i], name, known[i], slide(known[i])) for i in held], 0)
        out[label] = {'every frame turned and moved to fit': round(float(np.mean([drawn.best_yaw(outline, cut[i], name, known[i])[0] for i in held])), 2),
                      'frozen, angles by eye': round(float(np.mean([shape.apart(outline, cut[i], name, by_eye[i], old(by_eye[i]))[0] for i in held])), 2),
                      'frozen, angles from marks': round(float(frozen[0]), 2), 'frozen, angles from marks, ears included': round(float(frozen[1]), 2)}
        if label.startswith('half turn, one'):
            shown = slide
    gap = np.abs((yaw - np.interp(np.arange(len(yaw)), pick, by_eye) + 180) % 360 - 180)
    if name == 'Manju':
        gap[70 - first:75 - first] = 0  # no angle by eye inside the jump
    result = {'frames': len(yaw), 'frames with marks': int(sure.sum()), 'marks followed': table.count, 'typical miss of a mark, px': round(float(np.median(np.abs(table.off))), 2),
              'angle by eye minus marks': {'mean': round(float(gap[sure].mean()), 1), 'worst': round(float(gap[sure].max()), 1)}, 'frames used': len(use), 'frames checked': len(held), 'checked': out}
    boards = []
    outline = arms['half turn, one surface (Q7/e4)']
    for i in [held[k] for k in np.linspace(0, len(held) - 1, 5).round().astype(int)]:
        y = np.arange(3, height - 2)
        a, b = outline(y, known[i])
        boards.append({'picture': pictures[pick[i]], 'rows': y + top, 'left': a - shown(known[i]), 'right': b - shown(known[i]), 'yaw': known[i] % 360, 'frame': int(frames[i])})
    return name, result, {'frame': np.arange(len(yaw)) + first, 'marks': yaw, 'sure': sure, 'eye frames': frames, 'eye': by_eye, 'boards': boards}


def task(job):
    return character(job) if isinstance(job, str) else known_head(job)


def run(seeds=2):
    jobs = [(n, k) for n in paint.PARTS for k in range(seeds + 1)] + list(shape.CHARACTERS)
    with Pool(4) as pool:
        done = pool.map(task, jobs, chunksize=1)
    films, people = done[:-len(shape.CHARACTERS)], done[-len(shape.CHARACTERS):]
    result = {'known heads': {n: {'clean film' if k == 0 else f'film with errors {k}': x for m, k, x, _ in films if m == n} for n in paint.PARTS}, 'characters': {n: x for n, x, _ in people}}
    return {**{(n, k): b for n, k, _, b in films}, **{n: b for n, _, b in people}}, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run()[1], indent=1) + '\n')
