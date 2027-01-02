"""How far a model is from the drawn panels of a sheet: one signed number per height band, not a guess by eye.

    python base/qa/panel_check.py SHEET.png --glb MODEL.glb --out DIR --panel 0:.02,0,.265,1 --panel=-90:.51,0,.69,1
    python base/qa/panel_check.py SHEET.png --glb HEAD.glb --out DIR --panel 0:.03,0,.24,1 --sheet-lines .11,.71 --model-lines 1.79,1.42

--panel is YAW:x0,y0,x1,y1 with the box in fractions of the sheet; yaw 0 is the front, 90 the
figure's left side (nose to the left in the picture) and -90 its right side; a panel that fits the other side better is
reported. The sheet gets one scale and the model gets one scale, both from the first panel, crown to sole (a cowlick is not counted).
When the panel or the model ends somewhere else, name the same two heights on both sides, for example crown and chin:
--sheet-lines as fractions of the sheet's height, --model-lines in metres. Each view may only slide sideways, so
proportion errors stay visible; how far it slid is reported.

For every tenth of the height it prints the width error (positive: the model is wider than the drawing) and the centre shift
(positive: the model sits further right in the picture), in percent of the figure's height. The same shift in every band
means the camera or the crop is off; a band that differs from its neighbours is a shape error. Read nothing into less than
two pixels of the drawing; the size of one is printed. The board shows drawing,
model lines on the drawing, model, and what is left over (red: only drawn, blue: only modelled).

Laying the two figures on each other hides something, so panels.json names it under `registration`: the one scale of each
side and where it came from, how far every view slid, and how tall each view is against the first (without named lines each view
stands on its own sole). Where the figure sits in its box is not an error and is dropped.
Not separated from shape, and never corrected: a wrong camera angle, another pose, a wrong pair of lines. The
dressed Willow against itself: 20 degrees of yaw read as up to 4.5% of width, 12 degrees of looking down as 1.2%, and on
other parts it can be more. Settle the angle first.
It is a check of coarse proportions, not an acceptance test: accept on fixed cameras with the parts masked that must fit.
It compares outlines. Eyes, mouth and inner lines still need `sheet_overlay.py` or your own look at the board.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

try:
    from opposite_views import crown_part, foreground
    from posed_glb import PosedGLB
    from render_views import Camera, draw, frame, morph_weights
    from sheet_overlay import slide
except ImportError:  # imported as a package module
    from .opposite_views import crown_part, foreground
    from .posed_glb import PosedGLB
    from .render_views import Camera, draw, frame, morph_weights
    from .sheet_overlay import slide

HEIGHT = 600  # pixels from crown to sole, or between the two named lines
CANVAS = (720, 760)
FOOT = 710  # row of the sole or lower line


def crown_to_sole(mask, head=.17):
    """First row below a cowlick or bow, and the row after the sole. `head` is the share of the figure that is head."""
    ys = np.flatnonzero(mask.any(axis=1))
    part, _ = crown_part(mask, head)
    return ys[0] + (0 if part is None else part.shape[0]), ys[-1] + 1


def resize(mask, scale):
    h, w = mask.shape
    return np.asarray(Image.fromarray(mask).resize((round(w * scale), round(h * scale)))) > 0


def canvas(mask, foot=None):
    """The figure on a common canvas, sole (or row `foot`) on one line, centred sideways. Rows below `foot` are dropped."""
    out = np.zeros(CANVAS, bool)
    mask = mask if foot is None else mask[:foot]
    ys, xs = np.nonzero(mask)
    m = mask[ys.min():ys.max() + 1 if foot is None else foot, xs.min():xs.max() + 1][-700:]
    x = (CANVAS[1] - m.shape[1]) // 2
    if x < 0:
        raise ValueError('the figure is wider than the canvas; name two lines that are further apart')
    out[FOOT - m.shape[0]:FOOT, x:x + m.shape[1]] = m
    return out


def side_shift(ref, model, reach=60):
    """Sideways move in pixels that lays most of the model on the drawing."""
    return max(range(-reach, reach + 1), key=lambda s: (slide(model, s) & ref).sum())


def align(ref, model):
    moved = slide(model, side_shift(ref, model))
    if moved.sum() != model.sum():
        raise ValueError('figure left the canvas while aligning; use a wider canvas')
    return moved


def score(ref, model):
    """Overlap and distance between the two outlines, in percent of the height."""
    edge = lambda m: m & ~ndi.binary_erosion(m)
    a, b = edge(ref), edge(model)
    d = np.r_[ndi.distance_transform_edt(~b)[a], ndi.distance_transform_edt(~a)[b]] / HEIGHT * 100
    return {'iou': round(float((ref & model).sum() / (ref | model).sum()), 4),
            'contour_median_pct_height': round(float(np.median(d)), 2),
            'contour_p95_pct_height': round(float(np.percentile(d, 95)), 2)}


def bands(ref, model, count=10):
    """Signed width error and centre shift per height band, median over its rows. 0% is the crown, 100% the sole."""
    rows = np.flatnonzero(ref.any(1) & model.any(1))
    ends = lambda m: (np.argmax(m[rows], 1), m.shape[1] - np.argmax(m[rows][:, ::-1], 1))
    (l0, r0), (l1, r1) = ends(ref), ends(model)
    width, centre = ((r1 - l1) - (r0 - l0)) / HEIGHT * 100, ((r1 + l1) - (r0 + l0)) / 2 / HEIGHT * 100
    at, out = (rows - (FOOT - HEIGHT)) / HEIGHT, []
    for k in range(count):
        on = (at >= k / count) & (at < (k + 1) / count)
        if on.any():
            out.append({'from_pct': round(100 * k / count), 'to_pct': round(100 * (k + 1) / count),
                        'width_error_pct': round(float(np.median(width[on])), 2), 'centre_shift_pct': round(float(np.median(centre[on])), 2)})
    return out


def _tile(rgb, scale, foot, mask):
    """The colour panel placed as canvas() places its mask."""
    size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
    small, m = rgb.resize(size, Image.Resampling.LANCZOS), resize(mask, scale)
    m = m if foot is None else m[:foot]
    ys, xs = np.nonzero(m)
    out = Image.new('RGB', CANVAS[::-1], (250, 246, 240))
    # Pillow 13.1 uses Decimal for crop rounding; pass native integer coordinates.
    foot = int(ys.max() + 1 if foot is None else foot)
    width = int(xs.max() + 1 - xs.min())
    out.paste(small.crop((0, max(0, foot - 700), size[0], foot)), ((CANVAS[1] - width) // 2 - int(xs.min()), FOOT - min(700, foot)))
    return np.array(out)


def _box(text):
    yaw, _, box = text.rpartition(':')
    box = [float(x) for x in box.split(',')]
    if not yaw or len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise argparse.ArgumentTypeError('expected YAW:x0,y0,x1,y1 with fractions of the sheet')
    return float(yaw), box


def _pair(text):
    a, b = (float(x) for x in text.split(','))
    return a, b


def check(sheet, panels, parts, sheet_lines=None, model_lines=None, wire=None, threshold=22):
    """Numbers per panel, what laying them together removed, and board tiles. `panels` is [(yaw, box)], `parts` from PosedGLB.parts()."""
    w, h = sheet.size
    crops = [sheet.crop((round(b[0] * w), round(b[1] * h), round(b[2] * w), round(b[3] * h))) for _, b in panels]
    drawn = [foreground(c, threshold) for c in crops]
    if sheet_lines:
        k_ref = HEIGHT / ((sheet_lines[1] - sheet_lines[0]) * h)
        feet = [round((sheet_lines[1] * h - round(b[1] * h)) * k_ref) for _, b in panels]
    else:
        top, sole = crown_to_sole(drawn[0])
        k_ref, feet = HEIGHT / (sole - top), [None] * len(panels)
    refs = [canvas(resize(m, k_ref), f) for m, f in zip(drawn, feet)]
    middle, span, wide = frame(parts)
    size, foot = (1800, int(np.ceil(1800 * wide))), None
    if model_lines:
        k_model = HEIGHT / ((model_lines[0] - model_lines[1]) * size[0] / span)
        foot = round((size[0] / 2 - (model_lines[1] - middle[1]) * size[0] / span) * k_model)
    out, tiles, laid = [], [], []
    for i, (yaw, _) in enumerate(panels):
        got = draw(parts, Camera(middle, span, yaw, 0, size), ('clay', 'wire') if wire else ('clay',), wire=wire)
        if i == 0 and not model_lines:
            top, sole = crown_to_sole(got['mask'])
            k_model = HEIGHT / (sole - top)
        model = canvas(resize(got['mask'], k_model), foot)
        shift = side_shift(refs[i], model)
        moved = align(refs[i], model)
        tall = [round(int(np.ptp(np.flatnonzero(m.any(1))) + 1) / HEIGHT * 100, 2) for m in (refs[i], moved)]
        laid.append({'yaw': yaw, 'pitch': 0, 'box': panels[i][1], 'slid_pct': round(shift / HEIGHT * 100, 2), 'drawn_height_pct': tall[0], 'model_height_pct': tall[1]})
        turned = None
        if yaw % 180:  # sheets rarely say which way "side" looks, so the other side is tried as well
            other = canvas(resize(draw(parts, Camera(middle, span, -yaw, 0, size), ())['mask'], k_model), foot)
            turned = score(refs[i], align(refs[i], other))['iou']
        out.append({'yaw': yaw, 'drawing_pixel_pct': round(k_ref / HEIGHT * 100, 2), 'iou_from_the_other_side': turned, 'side_shift_pct': round(shift / HEIGHT * 100, 2), **score(refs[i], moved), 'bands': bands(refs[i], moved)})
        a, b = _tile(crops[i], k_ref, feet[i], drawn[i]), _tile(Image.fromarray(got['clay']), k_model, foot, got['mask'])
        b, over = np.roll(b, shift, 1), a.copy()
        over[moved & ~ndi.binary_erosion(moved, iterations=2)] = (0, 150, 210)
        if wire:
            lines = np.zeros(CANVAS, bool)
            y, x = np.nonzero(got['wire'])
            ys, xs = np.nonzero(resize(got['mask'], k_model)[:foot])
            base = ys.max() + 1 if foot is None else foot
            y, x = np.floor(y * k_model).astype(int) + FOOT - base, np.floor(x * k_model).astype(int) - xs.min() + (CANVAS[1] - (xs.max() + 1 - xs.min())) // 2 + shift
            ok = (y >= 0) & (y < FOOT) & (x >= 0) & (x < CANVAS[1])
            lines[y[ok], x[ok]] = True
            over[lines] = (205, 0, 160)
        left = np.full(over.shape, 255, np.uint8)
        left[refs[i] & moved], left[refs[i] & ~moved], left[moved & ~refs[i]] = (205, 205, 205), (214, 60, 60), (40, 130, 200)
        tiles.append(np.concatenate([a, over, b, left], 1))
    return out, {'projection': 'orthographic', 'scale_from': 'named lines' if sheet_lines else f'crown to sole at yaw {panels[0][0]:g}, cowlick left out',
                 'sheet_lines': sheet_lines, 'model_lines_m': model_lines, 'drawn_pixels_for_100_pct': round(HEIGHT / k_ref, 2),
                 'model_metres_for_100_pct': round(HEIGHT / k_model * span / size[0], 5), 'foot': 'the lower line' if sheet_lines else 'the sole of each view',
                 'views': laid}, tiles


def report(numbers, registration):
    """Plain lines for a person: what was laid on what, then the worst bands of each view."""
    r = registration
    lines = [f"100% is {r['drawn_pixels_for_100_pct']:g} pixels of the drawing and {r['model_metres_for_100_pct']:g} m of the model ({r['scale_from']}); feet on {r['foot']}"]
    for v in r['views']:
        if abs(v['drawn_height_pct'] - v['model_height_pct']) > 1.5:
            lines.append(f"  yaw {v['yaw']:g}: drawn {v['drawn_height_pct']}% tall, model {v['model_height_pct']}%: check pose, crop or lines before reading the bands")
    for v in numbers:
        lines.append(f"yaw {v['yaw']:g}: outlines {v['contour_median_pct_height']}% of the height apart in the middle, {v['contour_p95_pct_height']}% at the 95th percentile (one pixel of the drawing is {v['drawing_pixel_pct']}%)")
        if (v['iou_from_the_other_side'] or 0) > v['iou'] + .02:
            lines.append(f"  check the direction: the drawing fits yaw {-v['yaw']:g} better (overlap {v['iou_from_the_other_side']:.2f} against {v['iou']:.2f})")
        for b in sorted(v['bands'], key=lambda b: -abs(b['width_error_pct']))[:2]:
            lines.append(f"  {b['from_pct']}-{b['to_pct']}% down: {abs(b['width_error_pct'])}% too {'wide' if b['width_error_pct'] > 0 else 'narrow'}, centre {b['centre_shift_pct']:+}%")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('sheet', type=Path)
    ap.add_argument('--glb', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--panel', type=_box, action='append', required=True)
    ap.add_argument('--sheet-lines', type=_pair, help='upper,lower as fractions of the sheet height')
    ap.add_argument('--model-lines', type=_pair, help='the same upper,lower heights on the model in metres')
    ap.add_argument('--only', action='append', default=[])
    ap.add_argument('--hide', action='append', default=[])
    ap.add_argument('--morph', action='append', default=[], metavar='NAME=WEIGHT')
    ap.add_argument('--wire', action='append', default=[], help='draw the visible edges of these parts on the drawing')
    ap.add_argument('--threshold', type=int, default=22, help='colour difference from the paper that counts as figure')
    a = ap.parse_args()
    if bool(a.sheet_lines) != bool(a.model_lines):
        ap.error('--sheet-lines and --model-lines belong together')
    model, morphs = PosedGLB(a.glb), morph_weights(a.morph)
    parts = model.parts(a.only, a.hide, morphs)
    wire = {p.name for p in model.parts(a.wire, a.hide, morphs)} if a.wire else None
    numbers, registration, tiles = check(Image.open(a.sheet).convert('RGB'), a.panel, parts, a.sheet_lines, a.model_lines, wire, a.threshold)
    a.out.mkdir(parents=True, exist_ok=True)
    board = Image.fromarray(np.concatenate(tiles))
    pen = ImageDraw.Draw(board)
    for i, v in enumerate(numbers):
        pen.text((8, 8 + i * CANVAS[0]), f"yaw {v['yaw']:g}: drawing | model lines on it | model | left over", fill=(0, 0, 0))
    board.save(a.out / 'panels.png')
    (a.out / 'panels.json').write_text(json.dumps({'sheet': a.sheet.name, 'model': a.glb.name, 'model_sha256': hashlib.sha256(a.glb.read_bytes()).hexdigest(), 'morphs': morphs,
                                                   'parts': [p.name for p in parts], 'registration': registration, 'panels': numbers}, indent=1) + '\n')
    print(report(numbers, registration))


if __name__ == '__main__':
    main()
