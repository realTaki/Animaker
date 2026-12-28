"""Compare the actual visible profile of each source separately.
Skin colour and iris-pigment observations describe the rendered appearance,
not an inferred hidden ear. One shared crown scale, with all reported
horizontal offsets relative to its own nose. Cam changes are out of scope.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from base.fit.visible_handles import registered_box


def reg(im, head_pixels, mirror=False):
    size, affine = registered_box(im, head_pixels, 206, (123, 4), (246, 251))
    sampled = im.convert('RGB').transform(size, Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC)
    result = np.asarray(sampled, dtype=int)
    return result[:, ::-1].copy() if mirror else result


def runs(mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def trace(rgb):
    """Return a visible nose, iris, and ear aperture in the normalized profile."""
    r, g, b = rgb.astype(int, copy=False).transpose((2, 0, 1))
    skin = (r > 135) & (r > g+7) & (r > b+15)
    nose_rows = []
    for y in range(148, 172):
        spans = runs(nd.binary_closing(skin[y], iterations=2))
        supported = [x for x, end in spans if 22 < x < 88 and end-x >= 9]
        if supported:
            nose_rows.append((supported[0], y))
    if len(nose_rows) < 12:
        raise ValueError('Insufficient visible nose-support rows')
    nose_x = min(x for x, y in nose_rows)
    nose_y = np.median([y for x, y in nose_rows if x <= nose_x+1])

    blue = (b > r+22) & (b > g+10) & (g > .9*r) & (g > 82) & (b > 120)
    iris_window = blue[108:152, 45:92]
    labels, count = nd.label(iris_window)
    if not count:
        raise ValueError('No visible iris pigment in profile window')
    masses = np.bincount(labels.ravel())
    masses[0] = 0
    ys, xs = np.where(labels == np.argmax(masses))
    if (len(xs) < 8 or len(xs) > .48*iris_window.size or
            xs.min() == 0 or xs.max() == iris_window.shape[1]-1):
        raise ValueError('Insufficient or clipped iris observation')
    iris_x, iris_y = 45+xs.mean(), 108+ys.mean()

    # Last contiguous warm span: if hair obscures the anterior pinna,
    # report the visible aperture rather than hallucinating the ear root.
    ear_rows = []
    for y in range(128, 149, 2):
        spans = runs(nd.binary_closing(skin[y], iterations=2))
        supported = [(x, end) for x, end in spans if x > 95 and end <= 202 and end-x >= 7]
        if supported:
            ear_rows.append([y, *supported[-1]])
    if len(ear_rows) < 7:
        raise ValueError('Insufficient visible ear aperture')
    front, back = np.median(np.asarray(ear_rows)[:, 1:], axis=0)
    return {
        'nose': [float(nose_x), float(nose_y)], 'iris': [float(iris_x), float(iris_y)],
        'noseToIris': float(iris_x-nose_x), 'earFrontBackMedian': [float(front), float(back)],
        'noseToEarBack': float(back-nose_x), 'noseToEarFront': float(front-nose_x),
        'rows': [list(map(int, row)) for row in ear_rows],
    }


def visible_lock_curve(rgb, nose_x):
    """Measure the anterior lock only where it has a visible free profile edge.

    Windows and palette are for this fixed Pilot camera, not a universal hair
    detector. Holes, merged dark intervals, and ambiguous rows do not become
    invented observations. X is relative to the observed nose; rows keep the
    common crown-to-chin scale.
    """
    from .score_curtain_opening import labels
    _, skin, hair = labels(rgb)
    samples = []
    for y in range(130, 201, 2):
        line = nd.binary_closing(hair[y], iterations=2)
        choices = [
            (x0, x1) for x0, x1 in runs(line)
            if 35 <= x0 - nose_x <= 90 and 75 <= x1 - nose_x <= 112
            and 13 <= x1-x0 <= 52 and skin[y, x1:x1+7].any()
        ]
        if len(choices) == 1:
            start, end = choices[0]
            samples.append([y, int(start-nose_x), int(end-nose_x)])
    return samples

def compare_lock_curves(artist_rows, candidate_rows):
    """Use only rows measured in both; report both edges separately."""
    def observations(values):
        result = {}
        for y, front, back in values:
            if y in result or not np.isfinite((y, front, back)).all() or front >= back:
                raise ValueError('Invalid or duplicate profile row')
            result[y] = np.array([front, back])
        return result
    a, b = observations(artist_rows), observations(candidate_rows)
    shared = sorted(a.keys() & b.keys())
    if len(shared) < 10:
        raise ValueError('Too few common free-edge rows')
    residual = np.array([b[y] - a[y] for y in shared])
    return {'commonRows':len(shared), 'yRange':[int(shared[0]),int(shared[-1])],
            'frontEdgeMAEPx':float(np.mean(abs(residual[:,0]))),
            'backEdgeMAEPx':float(np.mean(abs(residual[:,1]))),
            'maxAbsPx':float(np.max(abs(residual)))}

def posterior_window_rows(rgb, nose_x):
    """Visible warm gap bounded by the front lock and the *posterior* curtain.

    These pixel ranges belong to Pilot's calibrated, nose-left 206-px profile.
    In a fully occluded row we do not invent an edge. In ambiguous rows, the
    first or last skin island may be the cheek/neck/collar rather than hair.
    The upper pinna and lower neck are separate validation windows.
    """
    r, g, b = rgb.astype(int, copy=False).transpose((2, 0, 1))
    skin = (r > 135) & (r > g + 7) & (r > b + 15)
    rows = []
    for y in range(125, 206):
        spans = [(int(i - nose_x), int(j - nose_x))
                 for i, j in runs(nd.binary_closing(skin[y], iterations=2))
                 if 78 < i - nose_x < 108 and 91 < j - nose_x < 145 and j-i >= 4]
        if len(spans) == 1:
            rows.append([y, *spans[0]])
    return rows


def compare_posterior_windows(reference, actual):
    """Report front and back border MAE separately for each anatomical band."""
    regions = {'upperEar': (125, 151), 'lobe': (151, 171), 'neck': (171, 202)}
    return {label: compare_lock_curves(
        [row for row in reference if lo <= row[0] < hi],
        [row for row in actual if lo <= row[0] < hi])
        for label, (lo, hi) in regions.items()}


def quantify(im, head_pixels, mirror=False):
    rgb = reg(im, head_pixels, mirror)
    result = trace(rgb)
    result['posteriorWindowRows'] = posterior_window_rows(rgb, result['nose'][0])
    result['visibleLockRows'] = visible_lock_curve(rgb, result['nose'][0])
    background = np.median(np.asarray(im.convert('RGB'))[:3], axis=(0, 1))
    # Lower posterior ear/neck window: background only, not skin or a shadow.
    result['posteriorAirPixels'] = int((np.linalg.norm(rgb[190:235, 142:189] - background, axis=2) < 25).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('author_sheet', type=Path)
    parser.add_argument('right_render', type=Path)
    parser.add_argument('left_render', type=Path)
    parser.add_argument('--aux-film', type=Path, help='4fps auxiliary Pilot turntable frame folder')
    # Expose scale for historical exports (321/391) vs the current calibrated
    # camera (322/382); never silently refit each rendered angle separately.
    parser.add_argument('--author-head', type=float, default=322.)
    parser.add_argument('--model-head', type=float, default=382.)
    args = parser.parse_args()
    with Image.open(args.author_sheet) as im:
        if im.size != (2000, 1125):
            raise ValueError('Expected the uncropped authored Pilot character sheet')
        out = {'primary-author': quantify(im.crop((535, 177, 1020, 840)), args.author_head)}
    for key, path, mirror in [('model-right', args.right_render, False), ('model-left', args.left_render, True)]:
        with Image.open(path) as im:
            if im.size != (480, 520):
                raise ValueError('Expected fixed 480×520 model camera')
            out[key] = quantify(im, args.model_head, mirror)
        out[key]['posteriorWindowVsAuthor'] = compare_posterior_windows(
            out['primary-author']['posteriorWindowRows'], out[key]['posteriorWindowRows'])
        out[key]['visibleLockVsAuthor'] = compare_lock_curves(out['primary-author']['visibleLockRows'],
                                                              out[key]['visibleLockRows'])
    if args.aux_film:
        for key, name, mirror in [('auxiliary-positive', '031.png', False), ('auxiliary-negative', '014.png', True)]:
            with Image.open(args.aux_film / name) as im:
                if im.size != (720, 1280):
                    raise ValueError('Unexpected auxiliary camera')
                out[key] = quantify(im, 511, mirror)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
