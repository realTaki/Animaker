"""Measure the Pilot artist sheet and same-camera renders; no generated input.

Run from the repo root with -m reference.pilot.calibration.measure_authored_eyes
SHEET FRONT.png REGISTERED_OBLIQUE.png PROFILE.png [--model-head PIXELS]. This measures visible
blue-pigment extents (not the whole eye or an inferred hidden globe). The
oblique pose is approximate. It never rescales, rotates or aligns either eye
independently. Camera export conventions are checked to avoid silent rescaling.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from base.fit.visible_handles import registered_box
from .score_temporal_placement import quantify


def pupil_observations(arr, iris):
    """Bound the separated dark-navy pupil at three thresholds, not the full iris.

    The eye has already been registered with the whole head. Reject components
    entering the safety margin: a side-on or occluded pupil need not be measurable.
    """
    r, g, b = arr.astype(int, copy=False).transpose((2, 0, 1))
    h, w = r.shape
    yy, xx = np.ogrid[:h, :w]
    cx, cy = np.rint(iris['center'])
    x0, y0, x1, y1 = iris['box']
    roi = (xx >= x0+3) & (xx <= x1-3) & (yy >= y0-4) & (yy <= y1-6)
    results = []
    for blue_ceiling in (85, 95, 105):
        mask = roi & (r < 65) & (g < 76) & (b < blue_ceiling) & (b > r+20) & (b > g+10)
        ids, count = ndimage.label(mask)
        candidates = []
        for i in range(1, count+1):
            y, x = np.where(ids == i)
            if len(x) < 10 or np.ptp(x) >= 20 or np.ptp(y) >= 26:
                continue
            if x.min() <= x0+3 or x.max() >= x1-3 or y.min() <= y0-4 or y.max() >= y1-6:
                continue
            candidates.append(((x.mean()-cx)**2 + (y.mean()-(cy-4))**2, x, y))
        if candidates:
            _, x, y = min(candidates, key=lambda v:v[0])
            results.append({'blueCeiling':blue_ceiling, 'span':[int(np.ptp(x)+1),int(np.ptp(y)+1)],
                            'areaPx':len(y), 'center':[round(float(x.mean()),2),round(float(y.mean()),2)]})
    return results


def measure_view(image, head_pixels, yaw):
    if yaw not in (0, 26, 90):
        raise ValueError("Unsupported authored Pilot view")
    size, affine = registered_box(image, head_pixels, 412, (246, 8), (492, 502))
    arr = np.asarray(image.convert("RGB").transform(size, Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC), dtype=int)
    r, g, b = arr.transpose((2, 0, 1))
    yy, xx = np.ogrid[:502, :492]
    # The three crops and hue/contrast calibration belong only to this character.
    window = (yy > 232) & (yy < 300) & (xx > 81) & (xx < (185 if yaw == 90 else 344))
    blue = (b > r+29) & (b > g+10) & (g > .8*r) & (g > 63) & (b > 116)
    labels, _ = ndimage.label(blue & window)
    out = []
    for index, spans in enumerate(ndimage.find_objects(labels), 1):
        y, x = spans
        dy, dx = np.where(labels[spans] == index)
        w, h = x.stop-x.start, y.stop-y.start
        if not (7 < w < 74 and 10 < h < 60 and len(dx) > 70):
            continue
        if (x.start <= 82 or x.stop >= (185 if yaw == 90 else 344) or
                y.start <= 233 or y.stop >= 300):
            raise ValueError("Iris observation clipped by the measurement window")
        out.append({"center":[round(float(x.start+dx.mean()), 2), round(float(y.start+dy.mean()), 2)],
                    "span":[w,h], "area":len(dx), "box":[x.start,y.start,x.stop-1,y.stop-1]})
    if len(out) != (1 if yaw == 90 else 2):
        raise ValueError(f"Expected clearly visible iris pigment in authored {yaw} degree view")
    result = {"irisVisible": sorted(out, key=lambda r:r["center"][0])}
    result["nearPupilObservations"] = pupil_observations(arr, result["irisVisible"][-1])
    if yaw == 90:
        result["noseIrisDx206"] = quantify(image, head_pixels)["noseToIris"]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("artist_sheet", type=Path)
    cli.add_argument("render", nargs=3, type=Path, metavar="PNG")
    cli.add_argument('--author-head', type=float, default=322, help='Whole-head authored scale, pixels')
    cli.add_argument('--model-head', type=float, default=382, help='Whole-head rendered scale, pixels; legacy cameras used 391')
    opts = cli.parse_args()
    report = {}
    with Image.open(opts.artist_sheet) as sheet:
        if sheet.size != (2000,1125):
            raise ValueError("Expected the uncropped authored Pilot sheet")
        for (yaw, x), frame in zip(((0,45),(26,1460),(90,535)), opts.render):
            report[f"artist#{yaw}"] = measure_view(sheet.crop((x,177,x+485,840)), opts.author_head, yaw)
            with Image.open(frame) as im:
                if im.size != (480,520):
                    raise ValueError(f"Unexpected camera size for {frame}")
                report[f"render#{yaw}"] = measure_view(im, opts.model_head, yaw)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
