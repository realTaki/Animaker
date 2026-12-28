"""Report exposed upper-lid skin *between* upper ink and visible cornea.

Input is a true depth-tested semantic pass of a standard asset, not the beauty
render. Role palette: globe blue, upper cover red and upper stroke magenta.
Columns that do not present ink above a visible globe are not evidence either
way. Reports both eyes together unless the caller explicitly supplies a crop.
Do not compare different viewport resolutions, poses or head registration.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def visible_seam(image, max_span=16):
    if type(max_span) is not int or max_span < 1:
        raise ValueError('max_span must be a positive pixel count')
    rgb = np.asarray(image.convert('RGB'), dtype=np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    globe = (blue - red > 70) & (blue - green > 70)
    lid = (red - green > 75) & (red - blue > 70)
    ink = (red - green > 55) & (blue - green > 55) & (abs(red - blue) < 32)
    heights = []
    for x in np.flatnonzero(globe.any(axis=0)):
        top = np.flatnonzero(globe[:, x])[0]
        preceding = np.flatnonzero(ink[:top + 1, x])
        if len(preceding) and top - preceding[-1] <= max_span:
            heights.append(int(lid[preceding[-1] + 1:top, x].sum()))
    return {'supported_columns': len(heights),
            'columns_with_skin': sum(k > 0 for k in heights),
            'interposed_skin_pixels': sum(heights),
            'max_skin_height_px': max(heights, default=0)}


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--max-span', default=16, type=int)
    args = parser.parse_args()
    for im in args.images:
        with Image.open(im) as frame:
            print(json.dumps({'name': im.name, **visible_seam(frame, args.max_span)}))
