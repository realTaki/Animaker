"""Measure the Pilot artist sheet and same-camera renders; no generated input.

Run from the repo root with -m reference.pilot.calibration.measure_authored_eyes
SHEET FRONT.png REGISTERED_OBLIQUE.png PROFILE.png. This measures visible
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
    if yaw == 90:
        result["noseIrisDx206"] = quantify(image, head_pixels)["noseToIris"]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("artist_sheet", type=Path)
    cli.add_argument("render", nargs=3, type=Path, metavar="PNG")
    opts = cli.parse_args()
    report = {}
    with Image.open(opts.artist_sheet) as sheet:
        if sheet.size != (2000,1125):
            raise ValueError("Expected the uncropped authored Pilot sheet")
        for (yaw, x, h), frame in zip(((0,45,322),(26,1460,321),(90,535,321)), opts.render):
            report[f"artist#{yaw}"] = measure_view(sheet.crop((x,177,x+485,840)), h, yaw)
            with Image.open(frame) as im:
                if im.size != (480,520):
                    raise ValueError(f"Unexpected camera size for {frame}")
                report[f"render#{yaw}"] = measure_view(im, 391, yaw)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
