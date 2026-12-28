"""Can a normal or depth picture be trusted as geometry? Numbers for the checks that are easy to get wrong by eye.

    python base/fit/guidance_maps.py normal MAP.png [--panels 3]
    python base/fit/guidance_maps.py depth MAP.png [--panels 3]

Normal maps: camera-space colours as tasks/README.md defines them, red to the right of the picture, green up, blue towards
the viewer. Reported are the share of pixels whose vector is really of length one, the share that faces the viewer, and
whether red and green grow in the right direction. On a rounded head the surface turns right on the right side and up at
the top, so a negative number there means a swapped or flipped channel (for example a map with green pointing down).
Depth maps: is it grey at all, how much of the range is used, how much is stuck at white or black.

The length and range numbers are those of the nine role maps in researches/Q2/e12/role-map-preflight, whose own rule was
95% within a quarter of length one. A map that passes is well formed; it can still be wrong. There, eyes disagreed between normal
and depth in every role, so use the broad skin and skull first, and `normal_integration.py` only inside smooth regions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def figure(rgb, kind):
    """Largest filled piece that is not the black background."""
    lit = rgb.max(2) > 24 if kind == 'normal' else rgb.mean(2) > 12
    label, _ = ndi.label(ndi.binary_closing(lit, np.ones((3, 3), bool)), np.ones((3, 3), bool))
    size = np.bincount(label.ravel())
    size[0] = 0
    if size.max() == 0:
        raise ValueError('the map is black everywhere')
    return ndi.binary_fill_holes(label == size.argmax())


def decode(rgb):
    """Unit vectors (right, up, towards the viewer) and the length each pixel had before it was made one."""
    n = np.asarray(rgb, float) / 127.5 - 1
    length = np.linalg.norm(n, axis=-1)
    return n / np.maximum(length, 1e-12)[..., None], length


def turning(n, mask):
    """How well red follows left to right and green follows bottom to top, -1 to 1, over the outline's own width and height."""
    y, x = np.nonzero(mask)
    across = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else None
    lo, hi = np.full(mask.shape[0], np.inf), np.full(mask.shape[0], -np.inf)
    np.minimum.at(lo, y, x)
    np.maximum.at(hi, y, x)
    top, bottom = np.full(mask.shape[1], np.inf), np.full(mask.shape[1], -np.inf)
    np.minimum.at(top, x, y)
    np.maximum.at(bottom, x, y)
    side = (2 * x - lo[y] - hi[y]) / np.maximum(hi[y] - lo[y], 1)
    height = (top[x] + bottom[x] - 2 * y) / np.maximum(bottom[x] - top[x], 1)
    return across(n[y, x, 0], side), across(n[y, x, 1], height)


def normal_map(rgb):
    mask = figure(rgb, 'normal')
    inside = ndi.distance_transform_edt(mask) >= 4
    n, length = decode(rgb)
    ln, z = length[inside], (rgb / 127.5 - 1)[..., 2][inside]
    right, up = turning(n, inside)
    out = {'pixels': int(inside.sum()), 'length_within_25pct': float(((ln >= .75) & (ln <= 1.25)).mean()),
           'length_within_10pct': float(((ln >= .9) & (ln <= 1.1)).mean()), 'length_median': float(np.median(ln)),
           'faces_viewer': float((z > 0).mean()), 'red_turns_right': right, 'green_turns_up': up}
    why = []
    if out['length_within_25pct'] < .95:
        why.append('many colours are not directions: a painted or lit picture, or a different encoding')
    if out['faces_viewer'] < .95:
        why.append('surface that faces away from the viewer: blue is not "towards the viewer"')
    for name, value in (('red', right), ('green', up)):
        if value is not None and value < 0:
            why.append(f'{name} runs the wrong way: flipped or swapped channel')
    return {**out, 'problems': why}


def depth_map(rgb):
    inside = ndi.distance_transform_edt(figure(rgb, 'depth')) >= 4
    d, spread = rgb.mean(2)[inside] / 255, rgb.max(2)[inside].astype(int) - rgb.min(2)[inside].astype(int)
    out = {'pixels': int(inside.sum()), 'grey': float((spread <= 2).mean()), 'range_p01_p99': np.quantile(d, [.01, .99]).tolist(),
           'near_white': float((d >= .98).mean()), 'near_black': float((d <= .03).mean())}
    why = []
    if out['grey'] < .95:
        why.append('the picture has colour, so brightness is not depth')
    if out['near_white'] > .05 or out['near_black'] > .05:
        why.append('part of the range is clipped')
    return {**out, 'problems': why}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('kind', choices=('normal', 'depth'))
    ap.add_argument('map', type=Path)
    ap.add_argument('--panels', type=int, default=1, help='equal panels side by side')
    ap.add_argument('--check', action='store_true', help='exit 1 when a panel has a problem')
    a = ap.parse_args()
    im, test = Image.open(a.map).convert('RGB'), normal_map if a.kind == 'normal' else depth_map
    got = [test(np.array(im.crop((i * im.width // a.panels, 0, (i + 1) * im.width // a.panels, im.height)))) for i in range(a.panels)]
    print(json.dumps(got, indent=1))
    raise SystemExit(1 if a.check and any(g['problems'] for g in got) else 0)


if __name__ == '__main__':
    main()
