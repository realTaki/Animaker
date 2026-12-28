"""Compare the authored crown colour/normal study with two fixed 3-D exports.

The second author sheet illustrates a desired form. It is not measured 3-D data.
The two real normal buffers are in view space (interpolated and per triangle).
All model versions share the BEFORE-camera alignment; no per-candidate recentering.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .score_temporal_wrap import AUTHOR, register


# Fixed author sheet coordinates on a 412px crown→chin registration.
BANDS = {
    0: ((213, 279), (290, 330)),
    26: ((185, 245), (265, 305)),  # withheld during Pilot root-section authoring
    90: ((135, 207), (211, 251)),
}


def image(path, size):
    with Image.open(path) as im:
        if im.size != size:
            raise ValueError(f'Expected {size}, got {im.size} in {path}')
        return im.convert('RGB')


def normals(rgb):
    v = gaussian_filter(rgb.astype(float) / 127.5 - 1, (1.8, 1.8, 0))
    return v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-9)


def angle(v, w):
    return np.rad2deg(np.arccos(np.clip((v*w).sum(2), -1, 1)))


def summary(field, mask):
    samples = field[mask]
    if samples.size < 100 or not np.isfinite(samples).all():
        raise ValueError('Insufficient common visible hair samples')
    return [round(float(t), 3) for t in (samples.mean(), np.quantile(samples, .9))]


def measure(author_colour, author_normal, before_rgb, after_rgb, before_pass, after_pass):
    orig = [image(p, (2000, 1125)) for p in [author_colour, author_normal]]
    out = {}
    for yaw, left in AUTHOR.items():
        views = [im.crop((left, 177, left+485, 840)) for im in orig]
        col, guide = [register(im, 322, views[0]) for im in views]
        baseline = image(before_rgb/f'dressed-{yaw}.png', (480, 520))

        def read(path):
            return register(image(path, (480, 520)), 382, baseline)

        colour = [read(p/f'dressed-{yaw}.png') for p in (before_rgb, after_rgb)]
        smooth, flat, ids = [[read(p/f'{k}-{yaw}.png') for p in (before_pass, after_pass)] for k in range(3)]
        hair = (col[..., 2] > col[..., 0]+8) & (col[..., 0] < 155)
        for part in ids:
            hair &= (part[..., 2] > 180) & (part[..., 0] < 60) & (part[..., 1] < 60)
        y, x = np.indices(hair.shape)
        v = list(map(normals, [guide, *smooth]))
        f = list(map(normals, flat))
        luminance = [gaussian_filter(np.einsum('ijk,k->ij', a, [.2126, .7152, .0722]), 1.3)
                     for a in [col, *colour]]
        out[str(yaw)] = {}
        for name, (lo, hi) in zip(('central', 'side'), BANDS[yaw]):
            mask = hair & (28 <= y) & (y < 103) & (lo <= x) & (x < hi)
            out[str(yaw)][name] = {
                'count': int(mask.sum()),
                'normalGrad5pxMeanP90_authored_before_after':
                    [summary(angle(n, np.roll(n, 5, axis=1)), mask) for n in v],
                'normalImageErrorMeanP90': [summary(angle(v[0], n), mask) for n in v[1:]],
                'triangleNormalImageErrorMeanP90': [summary(angle(v[0], n), mask) for n in f],
                'luma5pxContrastMeanP90':
                    [summary(abs(a-np.roll(a, 5, axis=1)), mask) for a in luminance],
            }
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['author_colour', 'author_normal', 'before_rgb', 'after_rgb', 'before_pass', 'after_pass']:
        parser.add_argument(name, type=Path)
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2))
