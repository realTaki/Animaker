"""Quick contour overlay: one reference panel against one model render.

A light first look before the full `multiview_diagnostics.py` board. It needs
two images and no manifest, masks or camera files. Both figures are cut from a
plain background, brought to the same crown-to-sole (or crown-to-crop) height
and foot line, and centred; the reference line art is then drawn in red over
the render. Use a long lens or an orthographic camera at the panel's angle.

    python base/qa/sheet_overlay.py SHEET.png RENDER.png OUT.png --box 0.02,0,0.265,1

Left to right: reference, render, overlay, outline difference (gray shared,
red reference only, blue model only). Prints outline IoU and contour error.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

try:
    from opposite_views import _box, foreground
except ImportError:  # imported as a package module
    from .opposite_views import _box, foreground

PAPER = (250, 246, 240)


def ink(rgb, strength=26):
    """Dark lines relative to their surroundings, so dark clothes are not all 'line'."""
    g = np.asarray(rgb.convert('L'), dtype=np.int16)
    soft = np.asarray(rgb.convert('L').filter(ImageFilter.GaussianBlur(7)), dtype=np.int16)
    return soft - g > strength


def fit(rgb, height, width):
    """Scale the figure to `height` and stand it on a common line. Returns image and mask."""
    mask = foreground(rgb)
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    k = height / (box[3] - box[1])
    size = (max(1, round((box[2] - box[0]) * k)), height)
    if size[0] > width:
        raise ValueError('figure is wider than the canvas; use a larger --width')
    at = ((width - size[0]) // 2, 10)
    im = Image.new('RGB', (width, height + 20), PAPER)
    im.paste(rgb.crop(box).resize(size, Image.Resampling.LANCZOS), at)
    m = Image.new('1', im.size)
    m.paste(Image.fromarray(mask).crop(box).resize(size), at)
    return im, np.asarray(m)


def slide(a, shift):
    """Move an image sideways. What leaves one edge is dropped; it never comes back on the other."""
    out = np.zeros_like(a)
    if shift > 0:
        out[:, shift:] = a[:, :-shift]
    elif shift < 0:
        out[:, :shift] = a[:, -shift:]
    else:
        out[:] = a
    return out


def compare(reference, render, height=900, width=800):
    """Return the four-image board and the numbers. Inputs are RGB images."""
    (a, ma), (b, mb) = fit(reference, height, width), fit(render, height, width)
    # One horizontal shift only: scale and foot line stay fixed, so proportion errors remain visible.
    # Search up to half the wider figure, with a margin that large, so no part can leave the canvas.
    margin = int(max(m.any(0).sum() for m in (ma, mb))) // 2
    wide = ((0, 0), (margin, margin))
    ma, mb, lines = np.pad(ma, wide), np.pad(mb, wide), np.pad(ink(a), wide)
    a, b = (Image.fromarray(np.pad(np.asarray(im), (*wide, (0, 0)), mode='edge')) for im in (a, b))
    shift = max(range(-margin, margin + 1), key=lambda s: int((slide(ma, s) & mb).sum()))
    ma, lines = slide(ma, shift), slide(lines, shift)
    over = np.array(b)
    over[lines & ndi.binary_dilation(ma, iterations=2)] = (225, 0, 40)
    diff = np.full(over.shape, 255, np.uint8)
    diff[ma & mb], diff[ma & ~mb], diff[mb & ~ma] = (205, 205, 205), (214, 60, 60), (40, 130, 200)
    board = Image.fromarray(np.concatenate([np.asarray(a), np.asarray(b), over, diff], axis=1))
    edge = [m & ~ndi.binary_erosion(m) for m in (ma, mb)]
    d = np.r_[ndi.distance_transform_edt(~edge[1])[edge[0]], ndi.distance_transform_edt(~edge[0])[edge[1]]] / height * 100
    return board, {'outline_iou': round(float((ma & mb).sum() / (ma | mb).sum()), 4),
                   'contour_median_pct_height': round(float(np.median(d)), 2),
                   'contour_p95_pct_height': round(float(np.percentile(d, 95)), 2),
                   'reference_shift_px': shift}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('sheet', type=Path)
    ap.add_argument('render', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--box', type=_box, default=[0, 0, 1, 1], help='reference panel: x0,y0,x1,y1 fractions of the sheet')
    ap.add_argument('--height', type=int, default=900)
    ap.add_argument('--width', type=int, default=800)
    args = ap.parse_args()
    sheet = Image.open(args.sheet).convert('RGB')
    w, h = sheet.size
    x0, y0, x1, y1 = args.box
    panel = sheet.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
    board, numbers = compare(panel, Image.open(args.render).convert('RGB'), args.height, args.width)
    board.save(args.output)
    print(json.dumps(numbers))
