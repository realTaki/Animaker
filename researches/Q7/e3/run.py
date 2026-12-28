"""Bald 3D heads of Pilot, Manju and Willow from this repository's AI sheets and turntable videos.

Every height of the head is a closed section with its own width, front reach, back reach, widest point and squareness.
`three` reads them from three sheet panels; `Free.fit` adjusts them to many video frames whose angle is only roughly known.
Level outlines only: nothing here has seen the head from above or below.

    python run.py --output result.json    (about three minutes on four cores)
"""
import argparse
import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'base' / 'fit'), str(ROOT / 'base' / 'qa')]
from section_rows import extents, mask_extents, ridge_at, rows_from_views, sample, section, squareness  # noqa: E402

TURN = [0, 45, 90, 135, 180, 225, 270, 315]


def grid(xs, ys):
    return [(xs[i], a, xs[i + 1], b) for a, b in ys for i in range(4)]


# yaw 0 is the front, 90 shows the face pointing left in the picture. `cut` is the number of pixel rows kept below the crown,
# `ink` the colour difference that counts as figure. Angles are the ones printed on, or meant by, each sheet.
SHEETS = {
    'Pilot': {'file': 'tasks/pilot/inputs/views/head-bald/bare-eight-view.png', 'yaw': [0, 30, 45, 52, 56, 60, 75, 90], 'box': grid([60, 460, 900, 1330, 1720], [(5, 385), (440, 825)]), 'cut': 300, 'ink': 14},
    'Manju': {'file': 'tasks/manju/inputs/views/head-bald/generated-eight-view.png', 'yaw': TURN, 'box': [(x + 5, y + 5, x + 345, y + 470) for y in (8, 547) for x in (8, 368, 730, 1092)], 'cut': 322, 'ink': 14},
    'Willow': {'file': 'tasks/willow/inputs/views/head-bald/generated-eight-view.png', 'yaw': TURN, 'box': grid([40, 400, 770, 1150, 1510], [(40, 470), (515, 930)]), 'cut': 322, 'ink': 10},
}
# `keys` are frames whose angle was read by eye (front, profile, back, other profile, front); between them the turn is taken as even.
# Manju's video mirrors itself between frames 72 and 74, so its turn is given in two pieces.
VIDEOS = {
    'Pilot': {'file': 'tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4', 'box': (60, 60, 660, 760), 'cut': 505, 'ink': 16, 'keys': [([240, 325, 392, 424, 466], [0, -90, -180, -270, -360])], 'profile': 325, 'colour': {0: 240, 270: 326, 180: 392, 90: 424}},
    'Manju': {'file': 'tasks/manju/inputs/turntables/gemini-bald-bust.mp4', 'box': (60, 40, 680, 760), 'cut': 520, 'ink': 10, 'keys': [([0, 72], [0, -80]), ([74, 88, 140, 176, 236], [72, 90, 180, 270, 360])], 'profile': 88, 'colour': {0: 0, 90: 88, 180: 140, 270: 176}},
    'Willow': {'file': 'tasks/willow/inputs/turntables/willow-gemini-turntable-silent.mp4', 'box': (380, 10, 900, 600), 'cut': 465, 'ink': 16, 'keys': [([0, 80, 132, 183, 230], [0, 90, 180, 270, 360])], 'profile': 80, 'colour': {0: 0, 90: 80, 180: 132, 270: 183}},
}
# Height ranges, as fractions of the kept height, that a person read off the front and side drawings.
EARS = {'Pilot': (.50, .82), 'Manju': (.55, .84), 'Willow': (.53, .82)}
NOSE = {'Pilot': (.60, .88), 'Manju': (.60, .86), 'Willow': (.58, .84)}


# --- pictures ----------------------------------------------------------------

def figure(rgb, cut, ink):
    """Mask of the largest figure on a plain background, from its crown down `cut` rows."""
    a = rgb.astype(int)
    paper = np.median(np.concatenate([a[:12].reshape(-1, 3), a[:, :6].reshape(-1, 3)]), 0)
    m = largest(np.abs(a - paper).max(2) > ink)
    top = int(np.flatnonzero(m.sum(1) > 3)[0])
    m = np.pad(m[top:top + cut], 1)
    m[-1] = True
    m = largest(ndi.binary_opening(ndi.binary_fill_holes(m)[1:-1, 1:-1], iterations=2))
    return {'mask': m, 'rgb': rgb[top:top + cut]}


def largest(m):
    label, n = ndi.label(m)
    return label == 1 + int(np.argmax(ndi.sum(m, label, range(1, n + 1))))


@lru_cache
def sheet(name):
    s = SHEETS[name]
    im = np.asarray(Image.open(ROOT / s['file']).convert('RGB'))
    return {yaw: figure(im[b:d, a:c], s['cut'], s['ink']) for yaw, (a, b, c, d) in zip(s['yaw'], s['box'])}


@lru_cache
def film(name):
    """All frames that are used, decoded once."""
    v = VIDEOS[name]
    want = sorted({*sequence(name)[0].tolist(), v['profile'], *v['colour'].values()})
    a, b, c, d = v['box']
    clip, out = cv2.VideoCapture(str(ROOT / v['file'])), {}
    for i in range(want[-1] + 1):
        ok, im = clip.read()
        if not ok:
            raise ValueError(f"{v['file']} ends at frame {i}")
        if i in want:
            out[i] = figure(im[b:d, a:c, ::-1], v['cut'], v['ink'])
    return out


def sequence(name):
    """Every fifth frame and its rough angle."""
    keys = VIDEOS[name]['keys']
    frames = np.arange(keys[0][0][0], keys[-1][0][-1] + 1, 5)
    yaw = np.interp(frames, *keys[0])
    for k in keys[1:]:
        yaw = np.where(frames >= k[0][0], np.interp(frames, *k), yaw)
    return frames, yaw


# --- comparing outlines ------------------------------------------------------

def without_ears(y, yaw, name):
    """Weights of the left and right outline: 0 where an ear sticks out instead of the head."""
    ear = (y >= EARS[name][0]) & (y <= EARS[name][1])
    turn = abs((yaw + 180) % 360 - 180)
    left, right = np.ones(len(y)), np.ones(len(y))
    if turn < 28 or turn > 152:
        left[ear] = right[ear] = 0
    elif turn < 66 or turn > 120:
        (right if yaw % 360 < 180 else left)[ear] = 0
    return left, right


def error(outline, mask, name, yaw):
    """Mean sideways outline distance in % of the kept height, ear rows left out, and the sideways slide that was removed."""
    H = len(mask)
    y = np.arange(3, H - 2)
    L, R = mask_extents(mask, y)
    a, b = outline(y, yaw)
    seen = np.isfinite(L)
    left, right = without_ears(y / H, yaw, name)
    use = np.r_[left * seen, right * seen] > 0
    d = np.r_[a - np.where(seen, L, a), b - np.where(seen, R, b)]
    slide = np.median(d[use])
    return float(np.abs(d - slide)[use].mean() / H * 100), float(slide)


def best_yaw(outline, mask, name, near):
    return min((error(outline, mask, name, t)[0], t) for t in np.arange(near - 25, near + 25.1, 2.5))


# --- fitting -------------------------------------------------------------------

def three(front, side, oblique, name):
    """Rows from the front and the left-facing side, one squareness from a 45 degree view."""
    H = len(front)
    rows, ridge = rows_from_views(front, side, [tuple(np.array(EARS[name]) * H)], [tuple(np.array(NOSE[name]) * H)], 2)
    return rows, ridge, squareness(rows, oblique, 45, ridge)[0]


class Free:
    """Curves over the height for width, front, back, place of the widest point and squareness, plus a nose ridge."""
    ANGLES = np.linspace(0, np.pi, 61)

    def __init__(self, name, height):
        self.name, self.H = name, height
        self.k = np.sort(np.r_[np.linspace(0, 1, 15), .02, .05])
        self.nose = np.linspace(*NOSE[name], 8)

    def unpack(self, q):
        n = len(self.k)
        return q[:5 * n].reshape(5, n), q[5 * n:5 * n + 8]

    def curves(self, q, y):
        P, r = self.unpack(q)
        w, f, b, c, p = PchipInterpolator(self.k, P, axis=1)(np.clip(y / self.H, 0, 1))
        return (np.maximum(w, 0), f, b, np.clip(c, .02, .98), np.clip(p, .4, 1.6)), np.maximum(np.interp(y / self.H, self.nose, r, left=0, right=0), 0)

    def sections(self, q, y, angles=ANGLES):
        (w, f, b, c, p), ridge = self.curves(q, y)
        s, k = np.sin(angles), np.cos(angles)
        middle = b + (f - b) * c
        x = w[:, None] * np.sign(s) * np.abs(s) ** p[:, None]
        k = np.sign(k) * np.abs(k) ** p[:, None]
        return x, middle[:, None] + np.where(k > 0, (f - middle)[:, None], (middle - b)[:, None]) * k, f + ridge

    def outline(self, q):
        def at(y, yaw):
            x, z, tip = self.sections(q, y)
            c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            u = np.concatenate([x * c - z * s, -x * c - z * s, (-tip * s)[:, None]], 1)
            return u.min(1), u.max(1)
        return at

    def start(self, rows, ridge, p):
        w, f, b = sample(rows, self.k * self.H)
        return np.r_[w, f, b, np.full(len(self.k), .5), np.full(len(self.k), p), np.interp(self.nose * self.H, ridge[:, 0], ridge[:, 1], left=0, right=0)]

    def fit(self, start, masks, yaws, turn=True):
        """Shape, one slide and (with `turn`) a small angle correction per frame, by robust least squares."""
        H, K, F = self.H, len(self.k), len(masks)
        y = np.unique(np.linspace(3, H - 3, 56).astype(int))
        seen = [mask_extents(m, y) for m in masks]
        rough = np.array(yaws, float)
        scale = np.r_[np.full(3 * K, 10.), np.full(2 * K, .1), np.full(8, 5.)]
        n = len(scale)
        first = self.outline(start)
        slide = [np.nanmedian(np.r_[np.subtract(e, first(y, t))]) for e, t in zip(seen, rough)]
        weights = [without_ears(y / H, t, self.name) for t in rough]
        ears = (self.k >= EARS[self.name][0] - .02) & (self.k <= EARS[self.name][1] + .02)

        def split(v):
            return start + v[:n] * scale, rough + v[n:n + F] * 10 * turn, slide + v[-F:] * 5

        def residual(v):
            q, yaw, move = split(v)
            at, out = self.outline(q), []
            for i in range(F):
                a, b = at(y, yaw[i])
                left, right = np.nan_to_num(a + move[i] - seen[i][0]), np.nan_to_num(b + move[i] - seen[i][1])
                # where an ear hides the head, the head may only stay inside it
                d = np.r_[np.where(weights[i][0] > 0, left, np.minimum(left, 0)), np.where(weights[i][1] > 0, right, np.maximum(right, 0))] / H * 100
                out.append(np.sign(d) * (2 * np.sqrt(1 + np.abs(d)) - 2))
            P, _ = self.unpack(q)
            out += [P[3] - .5, P[4] - .9, np.diff(P[3:], 2, axis=1).ravel() * 2, np.diff(P[:3, 1:], 2, axis=1).ravel() / H * 8, (P[0] - start[:K])[ears] / H * 400]
            even = np.where(np.abs(np.diff(rough, 2)) > 60, 0, np.diff(yaw - rough, 2))  # not across Manju's jump
            return np.concatenate([*out, even * .18, (yaw - rough) * .03, [yaw[0] - rough[0]]])
        q, yaw, _ = split(least_squares(residual, np.zeros(n + 2 * F), max_nfev=25, x_scale='jac').x)
        return q, yaw


def track(outline, masks, yaws, name):
    """Angle of every frame: the best path through all candidates within 40 degrees that does not jump."""
    step = np.arange(-40, 41, 4.)
    cost = np.array([[error(outline, m, name, t + d)[0] for d in step] for m, t in zip(masks, yaws)])
    jump = np.abs(step[:, None] - step[None]) * .03
    total, back = cost[0] + np.abs(step) * .1, []
    for c in cost[1:]:
        t = total[None] + jump
        back.append(t.argmin(1))
        total = t.min(1) + c
    path = [int(total.argmin())]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    return np.array(yaws) + step[path[::-1]]


def from_sheet(name):
    s = sheet(name)
    rows, ridge, p = three(*(s[t]['mask'] for t in (0, 90, 45)), name)
    return {'rows': rows, 'ridge': ridge, 'p': p}


def from_video(name):
    """Fit on the first half of the turn, test on the second, then fit again on all frames for the shown head."""
    frames, rough = sequence(name)
    pictures = film(name)
    masks = [pictures[i]['mask'] for i in frames]
    leftward = [m if t > 0 else m[:, ::-1] for m, t in zip(masks, rough)]
    profile = pictures[VIDEOS[name]['profile']]['mask']
    if rough[1] < 0 and name != 'Manju':
        profile = profile[:, ::-1]
    rows, ridge, p = three(masks[0], profile, leftward[int(np.argmin(np.abs(np.abs(rough) - 45)))], name)

    def simple(y, yaw):
        return extents(rows, y, yaw, p, ridge)
    yaws = track(simple, masks, rough, name)
    half = len(frames) // 2 + 1
    free = Free(name, len(masks[0]))
    q, first = free.fit(free.start(rows, ridge, p), masks[:half], yaws[:half])
    tested = [[best_yaw(o, masks[i], name, yaws[i])[0] for o in (simple, free.outline(q))] for i in range(half, len(frames))]
    q, yaws = free.fit(q, masks, np.r_[first, track(free.outline(q), masks, yaws, name)[half:]])
    return {'q': q, 'frames': frames, 'yaw': yaws, 'three_frames': np.mean(tested, 0)[0], 'half_turn': np.mean(tested, 0)[1]}


# --- the head as a surface, painted from its own pictures ------------------------

class Head:
    def __init__(self, name, source, model, around=360, levels=240):
        self.name, self.source, self.model = name, source, model
        self.H = H = (SHEETS if source == 'sheet' else VIDEOS)[name]['cut']
        t = np.linspace(0, 1, levels)
        y = (.35 * t ** 2.2 + .65 * t) * (H - 3)
        a = np.arange(around) / around * 2 * np.pi
        if source == 'sheet':
            rows, ridge, p = model['rows'], model['ridge'], model['p']
            y = np.clip(y, 0, rows[-1, 0])
            x, z = section(*sample(rows, y), p, a)
            nose = ridge_at(ridge, y)
            self.outline = lambda y, yaw: extents(rows, y, yaw, p, ridge)
        else:
            free = Free(name, H)
            x, z, _ = free.sections(model['q'], y, a)
            nose = free.curves(model['q'], y)[1]
            self.outline = free.outline(model['q'])
        width = np.maximum(np.abs(x).max(1) * .12, 1e-6)[:, None]
        z = z + nose[:, None] * np.exp(-(x / width) ** 2) * (np.cos(a) > 0)
        self.x, self.y, self.z = x, np.repeat(y[:, None], around, 1), z
        P = np.stack([x, -self.y, z], -1)
        n = np.cross(np.gradient(P, axis=0), np.roll(P, -1, 1) - np.roll(P, 1, 1))
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
        self.normal = n * np.sign((n[..., 0] * x + n[..., 2] * (z - z.mean(1, keepdims=True))).sum())
        self.colour = self.paint()

    def picture(self, yaw):
        """Closest picture and its angle."""
        if self.source == 'sheet':
            angles = SHEETS[self.name]['yaw']
            i = int(np.argmin([abs((t - yaw + 180) % 360 - 180) for t in angles]))
            return angles[i], sheet(self.name)[angles[i]]
        i = int(np.argmin(np.abs((self.model['yaw'] - yaw + 180) % 360 - 180)))
        return float(self.model['yaw'][i]), film(self.name)[self.model['frames'][i]]

    def paint(self):
        """Front and back pictures where the surface faces them, side pictures in between. A narrow blend, no eye alignment."""
        facing = np.degrees(np.arctan2(self.normal[..., 0], self.normal[..., 2]))
        turn = np.abs((facing + 180) % 360 - 180)
        no_back = self.source == 'sheet' and self.name == 'Pilot'
        front = 1 / (1 + np.exp((turn - 52) / .8))
        back = 0 if no_back else 1 / (1 + np.exp((140 - turn) / .8))
        colour, total = np.zeros((*self.x.shape, 3)), np.zeros(self.x.shape)
        for yaw in (0, 90) if no_back else (0, 90, 180, 270):
            at, d = self.picture(yaw) if self.source == 'sheet' else (yaw, film(self.name)[VIDEOS[self.name]['colour'][yaw]])
            _, slide = error(self.outline, d['mask'], self.name, at)
            near = ndi.distance_transform_edt(~ndi.binary_erosion(d['mask'], iterations=8), return_distances=False, return_indices=True)
            im = d['rgb'][near[0], near[1]].astype(float)
            for a in (at, -at) if no_back and yaw else (at,):
                t = np.radians(at)
                u = (self.x if a == at else -self.x) * np.cos(t) - self.z * np.sin(t) - slide
                c = np.stack([ndi.map_coordinates(im[..., j], [np.clip(self.y, 9, self.H - 4), np.clip(u, 0, im.shape[1] - 1)], order=1) for j in range(3)], -1)
                off = np.abs((facing - a + 180) % 360 - 180)
                w = front if yaw == 0 else back if yaw == 180 else np.clip(1 - front - back, 0, 1) * (off < 92) + 1e-6 * (off < 120)
                colour += c * w[..., None]
                total += w
        return colour / np.maximum(total, 1e-9)[..., None]

    def render(self, yaw, size=230, colour=True):
        t, k = np.radians(yaw), 2 * size / (self.H * 1.12)
        u, depth = self.x * np.cos(t) - self.z * np.sin(t), self.x * np.sin(t) + self.z * np.cos(t)
        n = self.normal
        nx, nz = n[..., 0] * np.cos(t) - n[..., 2] * np.sin(t), n[..., 0] * np.sin(t) + n[..., 2] * np.cos(t)
        light = np.clip(nx * -.4 + n[..., 1] * .45 + nz * .8, 0, 1)
        c = np.clip(self.colour if colour else np.array([232, 218, 206]) * (.42 + .58 * light)[..., None], 0, 255).astype(int)
        u, v = (u - (u.min() + u.max()) / 2) * k + size, (self.y + self.H * .06) * k
        im = Image.new('RGB', (2 * size, 2 * size), 'white')
        d = ImageDraw.Draw(im)
        i, j = np.nonzero(nz[:-1] > -.15)
        for q in np.argsort(depth[i, j]):
            a, b, e = i[q], j[q], (j[q] + 1) % self.x.shape[1]
            d.polygon([(u[a, b], v[a, b]), (u[a, e], v[a, e]), (u[a + 1, e], v[a + 1, e]), (u[a + 1, b], v[a + 1, b])], fill=tuple(c[a, b].tolist()))
        return im.resize((size, size), Image.LANCZOS)

    def overlay(self, yaw, picture, size=230):
        """Gray shared, red drawing only, blue model only."""
        m = picture['mask']
        e, slide = error(self.outline, m, self.name, yaw)
        a, b = self.outline(np.clip(np.arange(self.H), 1, self.H - 4), yaw)
        x = np.arange(m.shape[1])
        r = (x >= (a - slide)[:, None]) & (x < (b - slide)[:, None])
        q = np.full((*m.shape, 3), 255, np.uint8)
        q[m & r], q[m & ~r], q[r & ~m] = (205, 205, 205), (216, 58, 58), (40, 128, 200)
        return crop(q, m, size), e


def crop(rgb, mask, size=230):
    """Centre a picture on its figure, at the scale of `Head.render`."""
    H = len(mask)
    x = np.flatnonzero(mask.any(0))
    w, left, top = int(H * 1.12), (x[0] + x[-1]) // 2 - int(H * 1.12) // 2, int(H * .06)
    im = Image.new('RGB', (w, w), tuple(int(v) for v in rgb[2, 2]))
    im.paste(Image.fromarray(np.asarray(rgb)), (-left, top))
    return im.resize((size, size), Image.LANCZOS)


def run():
    """All fits, and the numbers worth recording."""
    with Pool(3) as pool:
        videos = dict(zip(VIDEOS, pool.map(from_video, VIDEOS)))
    models = {'sheet': {n: from_sheet(n) for n in SHEETS}, 'video': videos}
    result = {}
    for n in SHEETS:
        rows, ridge, p = (models['sheet'][n][k] for k in ('rows', 'ridge', 'p'))

        def outline(y, yaw):
            return extents(rows, y, yaw, p, ridge)
        v = videos[n]
        result[n] = {'sheet_error_percent': {str(t): round(error(outline, d['mask'], n, t)[0], 2) for t, d in sheet(n).items()},
                     'video_second_half_percent': {'three frames': round(float(v['three_frames']), 2), 'first half turn': round(float(v['half_turn']), 2)}}
    return models, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run()[1], indent=1) + '\n')
