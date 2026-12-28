"""From one turntable film of a bald head and a page of notes to a painted GLB with neck, eye openings and mouth.

    python base/fit/film_head.py look  notes.json OUT        numbered frames, and the front and the side frame enlarged with rulers
    python base/fit/film_head.py check notes.json OUT        your notes drawn on the film, with warnings
    python base/fit/film_head.py build notes.json OUT        OUT/head.glb, a report and pictures of the result

The notes hold what a person or an agent reads off the film by eye. Every number is a pixel of the film: x from the left, y from
the top, as any picture viewer shows it. What to read, and how to tell that it is right:
skills/design-to-3d/references/head-face/head-from-film.md. Measured in researches/Q2/e17.

    {"film": "turn.mp4",                        path, seen from the notes
     "box": [60, 60, 660, 840],                 optional: left, top, right, bottom of the part that shows only the figure
     "turn": [[0, 0], [232, 360]],              frame and rough angle at the start, the end and at every jump; the angle grows
                                                when the face first turns to the left of the picture
     "front": {"frame": 0, "chin": 541,
               "ear": [320, 460],               highest and lowest row of either ear
               "eye.R": [[x, y], ...], "eye.L": [...], "mouth": [...],
               "lean": 0},                      optional: degrees by which the head leans in this frame only
     "side": {"frame": 80, "ear": [310, 455], "nose": [330, 470], "throat": 560, "nape": 550, "cut": 570}}

eye.R is the eye on the left of the picture. `ear` and `nose` are top and bottom rows, `throat` and `nape` the last rows that
show bare neck below the chin and at the back, `cut` is where the model shall end.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'base/fit'), str(ROOT / 'base/qa'), str(ROOT / 'base/preview')]
from face_openings import closed_curve, on_ink, open_head, within, write_glb  # noqa: E402
from head_neck import JoinedHead, closed_surface, head_samples, outline, read_neck, row_edges, settle  # noqa: E402
from mesh_report import mesh_report, read_glb  # noqa: E402
from outline_surface import feature_smoothing, fit  # noqa: E402
from paint_views import paint  # noqa: E402
from turntable_angles import Turntable, follow  # noqa: E402

GRID, PAINTED = (72, 72), (300, 480)  # rows and columns of the mesh and of the painted picture
RED, BLUE, GREEN = (214, 40, 40), (30, 100, 200), (20, 140, 70)


# --- film ---------------------------------------------------------------------------------

def largest(m):
    label, n = ndi.label(m)
    return label == 1 + int(np.argmax(ndi.sum(m, label, range(1, n + 1)))) if n else m


class Film:
    """The turn as pictures and masks. Rows and columns stay those of the film."""

    def __init__(self, notes, folder):
        self.notes = notes
        self.turn = np.array(notes['turn'], float)
        self.first, last = int(self.turn[0, 0]), int(self.turn[-1, 0])
        path = Path(folder) / notes['film']
        clip = cv2.VideoCapture(str(path))
        self.pictures, self.masks = [], []
        for i in range(last + 1):
            ok, im = clip.read()
            if not ok:
                raise ValueError(f'{path} cannot be read at frame {i}')
            if i >= self.first:
                self.pictures.append(im[:, :, ::-1].copy())
        shape = self.pictures[0].shape
        a, b, c, d = notes.get('box', (0, 0, shape[1], shape[0]))
        for im in self.pictures:
            p = im[b:d, a:c].astype(int)
            paper = np.median(np.concatenate([p[:12].reshape(-1, 3), p[:, :6].reshape(-1, 3), p[:, -6:].reshape(-1, 3)]), 0)
            m = np.pad(np.abs(p - paper).max(2) > notes.get('ink', 14), 1)
            m[-1] = True  # the figure runs out of the picture below
            m = largest(ndi.binary_opening(ndi.binary_fill_holes(m)[1:-1, 1:-1], iterations=2))
            whole = np.zeros(im.shape[:2], bool)
            whole[b:d, a:c] = m
            self.masks.append(whole)
        self.crowns = [int(np.flatnonzero(m.sum(1) > 3)[0]) for m in self.masks]

    def __len__(self):
        return len(self.pictures)

    def at(self, frame):
        if not self.first <= frame < self.first + len(self):
            raise ValueError(f'frame {frame} is outside the turn')
        return int(frame) - self.first

    def head(self, k):
        """Mask and picture from the crown down."""
        top = self.crowns[k]
        return self.masks[k][top:], self.pictures[k][top:]


def turned(mask, rgb, degrees, about):
    """Mask and picture turned by `degrees` around a point."""
    h, w = mask.shape
    u, v = np.moveaxis(turn_points(np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1), -degrees, about), -1, 0).astype(np.float32)
    return (cv2.remap(mask.astype(np.uint8), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0,
            cv2.remap(np.ascontiguousarray(rgb), u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))


def turn_points(p, degrees, about):
    a = np.radians(degrees)
    x, y = np.moveaxis(np.asarray(p, float) - about, -1, 0)
    return about + np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)], -1)


def read_notes(path):
    path = Path(path)
    notes = json.loads(path.read_text())
    return notes, Film(notes, path.parent)


# --- pictures to read from ------------------------------------------------------------------

def font(size):
    try:
        return ImageFont.load_default(size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def ruled(picture, area, scale, step):
    """An enlarged part of a frame with a grid labelled in film pixels."""
    x0, y0, x1, y1 = (int(v) for v in area)
    im = Image.fromarray(picture[y0:y1, x0:x1]).resize((int((x1 - x0) * scale), int((y1 - y0) * scale)), Image.LANCZOS)
    pad = 44
    out = Image.new('RGB', (im.width + pad, im.height + 22), 'white')
    out.paste(im, (pad, 22))
    d = ImageDraw.Draw(out, 'RGBA')
    for x in range(-(-x0 // step) * step, x1, step):
        u = pad + (x - x0) * scale
        strong = x // step % 5 == 0
        d.line([(u, 22), (u, out.height)], fill=(0, 90, 200, 130 if strong else 50))
        if strong or step * scale > 34:
            d.text((u, 10), str(x), fill=(0, 60, 160), font=font(12), anchor='mm')
    for y in range(-(-y0 // step) * step, y1, step):
        v = 22 + (y - y0) * scale
        strong = y // step % 5 == 0
        d.line([(pad, v), (out.width, v)], fill=(0, 90, 200, 130 if strong else 50))
        if strong or step * scale > 14:
            d.text((pad - 4, v), str(y), fill=(0, 60, 160), font=font(12), anchor='rm')
    out.info['place'] = lambda p: [(pad + (x - x0) * scale, 22 + (y - y0) * scale) for x, y in p]
    return out


def contact(film, columns=8, count=48, width=170):
    """Evenly spaced frames with their numbers."""
    pick = np.unique(np.linspace(0, len(film) - 1, count).astype(int))
    h = int(width * film.pictures[0].shape[0] / film.pictures[0].shape[1])
    out = Image.new('RGB', (columns * width, -(-len(pick) // columns) * h), 'white')
    for n, k in enumerate(pick):
        im = Image.fromarray(film.pictures[k]).resize((width, h), Image.LANCZOS)
        ImageDraw.Draw(im).text((5, 4), str(k + film.first), fill=RED, font=font(18))
        out.paste(im, (n % columns * width, n // columns * h))
    return out


def whole_area(film, k):
    """Around the head, down to a quarter of its width below what is probably the chin."""
    mask = film.masks[k]
    top = film.crowns[k]
    rows = mask[top:top + int(.45 * mask.shape[0])]
    x = np.flatnonzero(rows.any(0))
    wide = np.ptp(x)
    return max(x[0] - 12, 0), max(top - 12, 0), min(x[-1] + 12, mask.shape[1]), min(int(top + 1.75 * wide), mask.shape[0])


def look(notes, film, out):
    contact(film).save(out / 'frames.png')
    done = ['frames.png']
    for name in ('front', 'side'):
        if 'frame' in notes.get(name, {}):
            k = film.at(notes[name]['frame'])
            area = whole_area(film, k)
            ruled(film.pictures[k], area, min(1500 / (area[2] - area[0]), 1500 / (area[3] - area[1])), 10).save(out / f'{name}.png')
            done.append(f'{name}.png')
    if 'chin' in notes.get('front', {}):
        k = film.at(notes['front']['frame'])
        top, tall = film.crowns[k], notes['front']['chin'] - film.crowns[k]
        x = np.flatnonzero(film.masks[k][top + int(.5 * tall)])
        middle, half = (x[0] + x[-1]) / 2, np.ptp(x) / 2
        for name, area in (('eye.R', (middle - half, .5, middle, .86)), ('eye.L', (middle, .5, middle + half, .86)), ('mouth', (middle - .2 * tall, .78, middle + .2 * tall, .98))):
            a = (area[0], top + area[1] * tall, area[2], top + area[3] * tall)
            ruled(film.pictures[k], a, 1400 / (a[2] - a[0]), 5).save(out / f'{name}.png')
            done.append(f'{name}.png')
    return done


# --- notes on the film ------------------------------------------------------------------------

def chin_in_profile(mask, height):
    """Row of the lowest point of the face in a side picture, from its outline alone: below the chin the outline jumps back to the
    throat. `mask` starts at the crown, `height` is a first guess."""
    first = mask & (np.cumsum(~mask & (np.cumsum(mask, 0) > 0), 0) == 0)
    band = first[int(.6 * height):int(1.2 * height)]
    L, R = row_edges(band, 0)
    # the face is on the side where the outline moves back more within these rows
    left = np.nanmax(L) - np.nanmin(L) > np.nanmax(R) - np.nanmin(R)
    x = L if left else -R
    tip = np.nanmin(x[int(.25 * height):int(.42 * height)])
    columns = np.arange(int(tip + .01 * height), int(tip + .12 * height)) if left else np.arange(int(-tip - .12 * height), int(-tip - .01 * height))
    low = mask.shape[0] - first[::-1][:, columns].argmax(0)
    below = np.flatnonzero(low < 1.15 * height)  # columns that end in the air and not in the neck
    return float(np.percentile(low[below], 90)) if len(below) else float('nan')


def face_in(notes, film):
    """Traced lines in head pixels of the upright front picture, and that picture with its mask."""
    f = notes['front']
    k = film.at(f['frame'])
    top, lean = film.crowns[k], f.get('lean', 0)
    lines = {n: np.array(f[n], float) - [0, top] for n in ('eye.R', 'eye.L', 'mouth')}
    about = np.vstack([lines['eye.R'], lines['eye.L']]).mean(0)
    mask, rgb = film.head(k)
    if lean:
        lines, (mask, rgb) = {n: turn_points(p, lean, about) for n, p in lines.items()}, turned(mask, rgb, lean, about)
    return lines, rgb, mask


def height_of(notes, film):
    return int(notes['front']['chin'] - film.crowns[film.at(notes['front']['frame'])])


def shares(notes, film):
    """Rows as parts of the head height; the ear from its highest to its lowest row in both frames."""
    f, s, tall = notes['front'], notes['side'], height_of(notes, film)
    out = {n: (np.array(s[n], float) - film.crowns[film.at(s['frame'])]) / tall for n in ('ear', 'nose', 'throat', 'nape', 'cut')}
    front = (np.array(f['ear'], float) - film.crowns[film.at(f['frame'])]) / tall
    return {**out, 'ear': np.array([min(front[0], out['ear'][0]), max(front[1], out['ear'][1])])}


def ink_at(rgb, points, reach, skin=None):
    """How much darker than its surroundings, or than `skin`, the picture gets within `reach` pixels above or below each point."""
    grey = rgb.astype(float).mean(2)
    x, y = np.round(points).astype(int).T
    x, far = np.clip(x, 0, grey.shape[1] - 1)[:, None], 3 * int(reach)
    rows = np.clip(y[:, None] + np.arange(-far, far + 1), 0, len(grey) - 1)
    strip = grey[rows, x]
    return (np.percentile(strip, 80, axis=1) if skin is None else skin) - strip[:, far - int(reach):far + int(reach) + 1].min(1)


def warnings(notes, film):
    """What is probably wrong with the notes. An empty list does not replace a look at the pictures."""
    out, s, tall = [], shares(notes, film), height_of(notes, film)
    k = film.at(notes['side']['frame'])
    found = chin_in_profile(film.head(k)[0], tall)
    if abs(found / tall - 1) > .035:  # the chin line of a side picture sits a little higher in most films
        out.append(f'chin: the outline of the side frame ends at row {found + film.crowns[k]:.0f} there, {abs(found / tall - 1) * 100:.1f}% of the height away from your row')
    if not .08 < s['ear'][1] - s['ear'][0] < .45 or not .3 < s['ear'][0] < .7:
        out.append('ear: usually starts between 40 and 60% of the way from crown to chin and is a fifth to a third of the height long')
    if not s['nose'][0] < s['nose'][1] < .95:
        out.append('nose: give the row between the eyes where the nose starts and the row under its base')
    if not 1 < s['throat'] or not s['nape'] <= s['cut'] + .02 or s['cut'] < 1.01:
        out.append('neck: throat and cut must lie below the chin, and nape not below the cut')
    m = film.head(k)[0]
    edge = np.array(row_edges(m, 0))
    face = 0 if np.nanargmin(edge[0]) > np.nanargmax(edge[1]) else 1  # the nose is the outermost point below the skull on its side
    rough = np.sin(np.radians(np.interp(notes['side']['frame'], *film.turn.T)))
    if abs(rough) > .5 and (rough > 0) != (face == 0):
        out.append(f'turn: the face looks to the {"right" if face else "left"} in the side frame, but your angles say the other side; change the sign of the angles')
    for name, e in (('throat', edge[face]), ('nape', edge[1 - face])):
        rows = np.arange(int(max(s[name] - .045, 1.02 if name == 'throat' else 0) * tall), min(int(s[name] * tall) + 1, len(m) - 1))
        if len(rows) > 5 and np.abs(np.diff(e[rows])).max() > .008 * tall:
            out.append(f'neck: the outline has a step just above your row for the {name}; a collar or a shoulder may start there')
    lines, rgb, mask = face_in(notes, film)
    eyes = [lines['eye.R'], lines['eye.L']]
    middle = [q.mean(0) for q in eyes]
    lean = np.degrees(np.arctan2(*(middle[1] - middle[0])[::-1]))
    if abs(lean) > 2:
        out.append(f'lean: the line through both eyes is {lean:+.1f} degrees off level. If the head leans in this frame only, set "lean" to {notes["front"].get("lean", 0) - lean:.1f}')
    for name, q in lines.items():
        if len(q) < (3 if name == 'mouth' else 8):
            out.append(f'{name}: more points, please (mouth 3 to 5, eyes 10 to 16)')
    if middle[0][0] > middle[1][0]:
        out.append('eyes: eye.R must be the one on the left of the picture')
    size = np.array([np.ptp(q, 0) for q in eyes])
    if np.abs(np.log(size[0] / size[1])).max() > .15:
        out.append(f'eyes: one opening is {np.exp(np.abs(np.log(size[0] / size[1])).max()) * 100 - 100:.0f}% larger than the other')
    inner, outer = sorted((eyes[0][:, 0].max(), eyes[1][:, 0].min()))
    between = rgb[int(eyes[0][:, 1].min()):int(eyes[0][:, 1].max()), int(inner + .25 * (outer - inner)):int(outer - .25 * (outer - inner))]
    for name, q in zip(('eye.R', 'eye.L'), eyes):
        line = closed_curve(q, 36)
        upper = line[line[:, 1] < line[:, 1].mean() - .2 * np.ptp(line[:, 1])]
        ok = (ink_at(rgb, upper, .012 * tall, np.median(between.mean(-1))) > 60).mean()
        if ok < .7:
            out.append(f'{name}: only {ok * 100:.0f}% of the upper line lies on or next to dark lash ink')
    ok = (ink_at(rgb, lines['mouth'], .014 * tall) > 8).mean()
    if ok < .5:
        out.append('mouth: no dark line next to most of your points')
    return out


def check(notes, film, out):
    """The notes drawn on the two frames."""
    k = film.at(notes['front']['frame'])
    area = whole_area(film, k)
    a = ruled(film.pictures[k], area, 1200 / (area[2] - area[0]), 10)
    d, place = ImageDraw.Draw(a), a.info['place']

    def row(draw, place, y, label, colour, area):
        p = place([(area[0], y), (area[2], y)])
        draw.line(p, fill=colour, width=2)
        draw.text((p[0][0] + 4, p[0][1] - 2), label, fill=colour, font=font(18), anchor='lb')
    row(d, place, notes['front']['chin'], 'chin', RED, area)
    row(d, place, film.crowns[k], 'crown (found)', GREEN, area)
    row(d, place, notes['front']['ear'][0], 'ear top', BLUE, area)
    row(d, place, notes['front']['ear'][1], 'ear bottom', BLUE, area)
    for name in ('eye.R', 'eye.L'):
        q = np.array(notes['front'][name], float)
        line = closed_curve(q, 72, (.002 * height_of(notes, film)) ** 2)
        d.line(place([*line, line[0]]), fill=GREEN, width=2)
        for p in place(q):
            d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], outline=RED, width=2)
    d.line(place(notes['front']['mouth']), fill=RED, width=2)
    k = film.at(notes['side']['frame'])
    area = whole_area(film, k)
    b = ruled(film.pictures[k], area, a.height / (area[3] - area[1] + 22), 10)
    d, place, s = ImageDraw.Draw(b), b.info['place'], notes['side']
    row(d, place, film.crowns[k] + height_of(notes, film), 'chin of the front frame', RED, area)
    for label, y, colour in (('ear top', s['ear'][0], BLUE), ('ear bottom', s['ear'][1], BLUE), ('nose top', s['nose'][0], GREEN), ('nose bottom', s['nose'][1], GREEN), ('throat', s['throat'], BLUE), ('nape', s['nape'], GREEN), ('cut', s['cut'], RED)):
        row(d, place, y, label, colour, area)
    page = Image.new('RGB', (a.width + b.width, max(a.height, b.height)), 'white')
    page.paste(a, (0, 0)), page.paste(b, (a.width, 0))
    page.save(out / 'check.png')
    return warnings(notes, film)


# --- the head ------------------------------------------------------------------------------------

def angles(notes, film):
    """Angle of every frame from marks on the head, which frames can be trusted, and the slide that brings the axis to 0."""
    frames, rough = film.turn.T
    cuts = tuple(int(b) - film.first for a, b in zip(frames, frames[1:]) if b - a <= 2)
    guess = np.interp(np.arange(len(film)) + film.first, frames, rough)
    tall = height_of(notes, film)
    inside = []
    for m, top in zip(film.masks, film.crowns):
        m = ndi.binary_erosion(m, iterations=14)
        m[top + int(.93 * tall):] = False
        inside.append(m)
    x = np.flatnonzero(film.masks[film.at(notes['front']['frame'])][film.crowns[0] + int(.3 * tall)])
    whole = abs(abs(rough[-1] - rough[0]) - 360) < 15 or bool(cuts)
    table = Turntable(follow(film.pictures, inside, cuts, closed=whole), guess, (x[0] + x[-1]) / 2, cuts, tall)
    return table.yaw, table.trusted(), -(table.axis + table.middle * np.cos(np.radians(table.yaw)))


def is_ear(s, ear):
    def test(X):
        turn = np.degrees(np.arctan2(np.abs(X[:, 0]), X[:, 2] - s.centre[2]))
        return (X[:, 1] > ear[0] * s.height) & (X[:, 1] < ear[1] * s.height) & (turn > 50) & (turn < 135)
    return test


def shape(notes, film, yaw, sure, slides, every=5):
    """The joined head from every fifth trusted frame, the angles and slides after the fit, and the frames used."""
    H, part = height_of(notes, film), shares(notes, film)
    use = [k for k in range(0, len(film), every) if sure[k]]

    masks, t, x = [film.head(k)[0] for k in use], [float(yaw[k]) for k in use], [float(slides[k]) for k in use]
    side = [k for k in range(len(use)) if abs(np.sin(np.radians(t[k]))) > .9]
    if not side:
        raise ValueError('no trusted frame shows the head from the side')
    edges = [np.array(row_edges(masks[k], x[k]))[:, int(.3 * H)].mean() * -np.sign(np.sin(np.radians(t[k]))) for k in side]
    centre_z = float(np.median(edges))
    front, back, end = (part[n] * H for n in ('throat', 'nape', 'cut'))
    neck, _ = read_neck(masks, t, x, 1.012 * H, front, back, H)
    s = closed_surface(H, centre_z)
    samples = [head_samples(m, a, b, neck, 1.01 * H, H // 62) for m, a, b in zip(masks, t, x)]
    nose, ear = part['nose'], part['ear'] + [-.01, .01]
    up, turn = feature_smoothing(s, tuple(nose), (.01, .02))

    def care(X):
        return (X[:, 1] > (nose[0] - .02) * H) & (X[:, 1] < (nose[1] + .02) * H) & (X[:, 2] > centre_z) & (np.abs(X[:, 0]) < .06 * H)
    r, t2, moved, _ = fit(s, s.ball(.40), [(a, 0) for a in t], samples, smooth_up=up, smooth_round=turn, skip=is_ear(s, ear), care=care, move='turn')
    x = [b - m[0] for b, m in zip(x, moved)]
    model = settle(JoinedHead(s, r, neck, end), masks, t2, x, front, back)
    # carry the small corrections over to the frames in between
    k = np.arange(len(film))
    return model, yaw + np.interp(k, use, np.array(t2) - t), slides + np.interp(k, use, np.array(x) - [slides[i] for i in use]), use


def nearest_frame(yaw, angle, sure):
    off = np.abs((yaw - angle + 180) % 360 - 180) + 20 * ~sure
    return int(off.argmin())


def colour(notes, film, model, yaw, slides, sure):
    """The painted picture, from the front frame and the ones nearest to 90, 180 and 270 degrees."""
    part, H = shares(notes, film), model.height
    pick = {0: film.at(notes['front']['frame']), **{a: nearest_frame(yaw, a, sure if a != 180 else sure | True) for a in (90, 180, 270)}}
    _, rgb, mask = face_in(notes, film)
    pictures = {a: (*film.head(k)[::-1], slides[k]) for a, k in pick.items()}
    pictures[0] = (rgb, mask, slides[pick[0]])
    grid, normal = model.mesh(*PAINTED)
    x, y, z = np.moveaxis(grid, 2, 0)
    turn = np.arange(grid.shape[1]) / grid.shape[1] * 2 * np.pi
    lowest = (part['nape'] + (part['throat'] - part['nape']) * (1 + np.cos(turn)) / 2) * H - 9
    c = paint(x, y, z, normal, H, pictures, part['ear'][1] + .02, neck=(model.neck_row, lowest, H), detail=4)
    c = np.concatenate([c, c[:, :1]], 1)
    return Image.fromarray(c.clip(0, 255).astype(np.uint8)).resize((2048, 1024), Image.LANCZOS), pick


def openings(notes, film, slide, height):
    lines, rgb, _ = face_in(notes, film)
    eyes = {n: closed_curve(lines[n], 36, (.002 * height) ** 2) + [slide, 0] for n in ('eye.R', 'eye.L')}
    return eyes, on_ink(rgb, lines['mouth'], .014 * height) + [slide, 0], rgb


def outline_error(model, film, yaw, slides, frames, ear, low=None):
    """Mean sideways distance between film and model outline in % of the height, ear rows left out, with the place in the picture
    adjusted. Down to `low`, a part of the height."""
    H, grid = model.height, model.mesh(120, 180)[0]
    y = np.arange(4, (low or .98) * H, 4) + .5
    keep = (y < (ear[0] - .01) * H) | (y > (ear[1] + .01) * H)
    out = []
    for k in frames:
        e = np.array(row_edges(film.head(k)[0], slides[k]))[:, y.astype(int)]
        d = (np.array(outline(grid, y, yaw[k])) - e)[:, keep]
        out.append(np.nanmean(np.abs(d - np.nanmedian(d))) * 100 / H)
    return float(np.mean(out))


def build(notes, film, path):
    """Write the GLB. Returns the report and everything a study may want to look at."""
    path = Path(path)
    yaw, sure, slides = angles(notes, film)
    model, yaw, slides, used = shape(notes, film, yaw, sure, slides)
    H = model.height
    picture, pick = colour(notes, film, model, yaw, slides, sure)
    eyes, mouth, front = openings(notes, film, slides[pick[0]], H)
    parts, _ = open_head(model.mesh(*GRID)[0], H, eyes, mouth, front, slides[pick[0]], lambda row, turn: model.texture_place(row, turn, GRID[0], PAINTED))
    write_glb(path, parts, H, model.s.centre[2], picture)
    read = read_glb(path)
    each = {n.split('/')[0]: mesh_report(*q) for n, q in read.items()}
    shift = np.cumsum([0] + [len(v) for v, _ in read.values()])
    together = mesh_report(np.vstack([v for v, _ in read.values()]), np.vstack([f + s for (_, f), s in zip(read.values(), shift)]))
    unused = [k for k in range(2, len(film), 5) if sure[k] and k not in used]
    report = {'height in film pixels': H, 'frames with a trusted angle': f'{int(sure.sum())} of {len(film)}', 'frames used for the shape': len(used),
              'angle found for the front frame': round(float(yaw[pick[0]]), 1),
              'frames used for paint': {str(a): k + film.first for a, k in pick.items()},
              'outline error on unused frames, % of height': round(outline_error(model, film, yaw, slides, unused, shares(notes, film)['ear']), 2),
              'triangles': sum(r['triangles'] for r in each.values()), 'crossings': together['selfCrossings'], 'folds': sum(r['folds'] for r in each.values()),
              'wrongly turned edges': sum(r['wronglyTurnedEdges'] for r in each.values()), 'open edges of the head': each['head']['openEdges'], 'expected': 96}
    return report, {'model': model, 'yaw': yaw, 'slides': slides, 'sure': sure, 'picture': picture, 'unused': unused, 'eyes': eyes, 'mouth': mouth}


def result_sheet(notes, film, path, yaw, model, size=360):
    """Film frames above the model at the same angles, then plain shading, then from below, above and behind."""
    from glb_tiles import render
    order = [nearest_frame(yaw, a, np.ones(len(film), bool)) for a in (0, 45, 90, 180, 315)]
    H = model.height
    low = max(shares(notes, film)['cut'], 1.05)
    at, half = [0, -low / 2, 0], .56 * low
    tiles = [{'glb': 'head', 'yaw': float(yaw[k]), 'pitch': 0, 'at': at, 'half': half, 'look': look} for look in ('paint', 'clay') for k in order]
    tiles += [{'glb': 'head', 'yaw': a, 'pitch': p, 'at': at, 'half': half, 'look': 'paint'} for a, p in ((30, -35), (330, -35), (180, -25), (150, 20), (0, 35))]
    mine = render({'head': path}, tiles, columns=5, size=size)
    page = Image.new('RGB', (5 * size, 4 * size), 'white')
    for n, k in enumerate(order):
        mask, rgb = film.head(k)
        rows = np.flatnonzero(mask[int(.2 * H):int(.5 * H)].any(0))
        x, r = (rows[0] + rows[-1]) / 2, half * H
        c = Image.fromarray(rgb).transform((size, size), Image.AFFINE, (2 * r / size, 0, x - r, 0, 2 * r / size, low / 2 * H - r), Image.BICUBIC, fillcolor=(255, 255, 255))
        page.paste(c, (n * size, 0))
    page.paste(mine, (0, size))
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('look', 'check', 'build'))
    parser.add_argument('notes', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    notes, film = read_notes(args.notes)
    if args.what == 'look':
        print('wrote', ', '.join(look(notes, film, args.out)), 'to', args.out)
        return
    found = check(notes, film, args.out)
    print('\n'.join('CHECK ' + w for w in found) or 'no warnings; now compare check.png with the drawing yourself')
    if args.what == 'build':
        report, more = build(notes, film, args.out / 'head.glb')
        off = report['angle found for the front frame']
        if abs(off) > 3:
            found.append(f'front: this frame shows the head {abs(off):.0f} degrees off the front; take a neighbouring one, or the eyes sit wrong')
        report['warnings'] = found
        (args.out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
        print(json.dumps(report, indent=1))
        if shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser'):
            result_sheet(notes, film, args.out / 'head.glb', more['yaw'], more['model']).save(args.out / 'result.png')


if __name__ == '__main__':
    main()
