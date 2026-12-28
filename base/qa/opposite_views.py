"""Mirror check for two opposite views of one reference sheet.

Two orthographic silhouettes taken 180 degrees apart are exact mirror images,
whatever the object is. A panel that matches its opposite panel better
*unmirrored* is therefore a repeated or wrongly turned view. No camera fit, 3D
model or training is needed. `whole` tests the full outline; `part` tests what
stands above the crown (cowlick, bow, horn). Each says `consistent`,
`conflict` or `abstain`. A near-symmetric outline such as front/back abstains.
"""
import argparse
import json

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SIZE = 96  # normalized part height, px


def foreground(rgb, threshold=22):
    """Main figure of a panel on a plain background, as a filled boolean mask."""
    a = np.asarray(rgb, dtype=np.int16)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    ink = np.abs(a - np.median(border, axis=0)).max(axis=2) > threshold
    ink = ndi.binary_fill_holes(ndi.binary_closing(ink, iterations=2))
    labels, n = ndi.label(ink)
    if not n:
        raise ValueError('empty panel')
    return labels == 1 + int(np.argmax(ndi.sum(ink, labels, range(1, n + 1))))


def crown_part(mask, head_zone, crown=0.30):
    """Rows from the topmost pixel to where the outline reaches `crown` x head width."""
    ys, xs = np.nonzero(mask)
    top, height = ys.min(), np.ptp(ys) + 1
    zone = mask[top:top + max(8, int(round(head_zone * height)))]
    # Longest solid run, not left-to-right extent: a wide hooked cowlick has a
    # large extent but only thin runs, so extent would cut it off too early.
    extent = np.array([longest_run(r) for r in zone])
    stop = int(np.argmax(extent >= crown * extent.max()))
    if stop < 4:
        return None, stop / extent.max()
    part = zone[:stop]
    x = np.flatnonzero(part.any(axis=0))
    return part[:, x[0]:x[-1] + 1], stop / extent.max()


def longest_run(row):
    edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
    return int((edges[1::2] - edges[::2]).max()) if len(edges) else 0


def _normalize(part):
    w = max(1, round(part.shape[1] * SIZE / part.shape[0]))
    return np.asarray(Image.fromarray(part).resize((w, SIZE))) > 0


def shifted_iou(a, b):
    """Best IoU over horizontal shifts of two equal-height masks."""
    wa, wb = a.shape[1], b.shape[1]
    canvas = np.zeros((SIZE, wa + 2 * wb), bool)
    canvas[:, wb:wb + wa] = a
    area = a.sum() + b.sum()
    inter = max(int((canvas[:, s:s + wb] & b).sum()) for s in range(wa + wb + 1))
    return inter / (area - inter)


def whole_view(mask_a, mask_b, margin=0.05):
    """Same test on the full outline: catches repeated or flipped panels."""
    def crop(m):
        ys, xs = np.nonzero(m)
        return _normalize(m[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    a, b = crop(mask_a), crop(mask_b)
    mirrored, direct = shifted_iou(a, b[:, ::-1]), shifted_iou(a, b)
    return {'mirrored_iou': round(mirrored, 3), 'direct_iou': round(direct, 3),
            'verdict': 'consistent' if mirrored - direct > margin else 'conflict' if direct - mirrored > margin else 'abstain'}


def compare(mask_a, mask_b, head_zone, margin=0.15, min_height=0.12):
    """Compare a view with its opposite view."""
    (a, ha), (b, hb) = crown_part(mask_a, head_zone), crown_part(mask_b, head_zone)
    out = {'part_height_over_head_width': [round(float(ha), 3), round(float(hb), 3)]}
    if a is None or b is None or min(ha, hb) < min_height:
        return {**out, 'verdict': 'abstain', 'reason': 'no part above the crown'}
    a, b = _normalize(a), _normalize(b)
    mirrored, direct = shifted_iou(a, b[:, ::-1]), shifted_iou(a, b)
    gap = mirrored - direct
    verdict = 'consistent' if gap > margin else 'conflict' if gap < -margin else 'abstain'
    out.update(mirrored_iou=round(mirrored, 3), direct_iou=round(direct, 3), verdict=verdict)
    if verdict == 'abstain':
        out['reason'] = 'part is too symmetric to tell'
    return out


def check(mask_a, mask_b, head_zone=0.5):
    return {'part': compare(mask_a, mask_b, head_zone), 'whole': whole_view(mask_a, mask_b)}


def crop_panel(image, box):
    """Panel mask from an RGB sheet; `box` is x0,y0,x1,y1 as fractions of the sheet."""
    w, h = image.size
    x0, y0, x1, y1 = box
    return foreground(image.convert('RGB').crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))))


def _box(text):
    box = [float(v) for v in text.split(',')]
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise argparse.ArgumentTypeError('expected x0,y0,x1,y1 as fractions between 0 and 1')
    return box


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('sheet')
    ap.add_argument('--a', type=_box, required=True, help='one panel: x0,y0,x1,y1 fractions')
    ap.add_argument('--b', type=_box, required=True, help='the panel nominally 180 degrees away')
    ap.add_argument('--head-zone', type=float, default=0.5, help='fraction of figure height that is head (about 0.17 for full bodies)')
    args = ap.parse_args()
    im = Image.open(args.sheet)
    print(json.dumps(check(crop_panel(im, args.a), crop_panel(im, args.b), args.head_zone), indent=1))
