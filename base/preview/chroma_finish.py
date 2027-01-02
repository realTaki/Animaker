"""Optional display-space color softness for a *finished opaque* 8-bit RGB frame.

    python base/preview/chroma_finish.py input.png proof.png --strength 0.7

One full-resolution, two-axis binomial pass at output pixel scale; strength
mixes color only. Work on final sRGB display codes, not scene-linear lighting
or QA/ID/depth passes. Output is an opaque PNG, never a change to the asset.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def chroma_finish(rgb, strength=1.0):
    """Spread chroma while protecting Rec.709-weighted *encoded* luma Y'."""
    a = np.asarray(rgb)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 3 or min(a.shape[:2]) == 0:
        raise ValueError("expected a nonempty opaque uint8 RGB frame")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be from 0 to 1")
    if strength == 0:
        return a.copy()
    src = a.astype(np.float32)
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    y = (src @ weights)[..., None]
    c = src - y
    spread = c
    for axis in (0, 1):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        p = np.pad(spread, pad, mode="edge").swapaxes(0, axis)
        spread = ((p[:-2] + 2*p[1:-1] + p[2:]) * .25).swapaxes(0, axis)
    delta = strength * (spread - c)
    # Walk along the candidate color displacement only as far as the first
    # channel could leave gamut. Per-channel clipping would change the luma.
    room = np.where(delta > 0, 255 - src, src)
    bound = np.divide(room, np.abs(delta), out=np.ones_like(delta), where=delta != 0)
    step = np.minimum(1, bound.min(axis=-1, keepdims=True))
    return np.rint(np.clip(src + delta*step, 0, 255)).astype(np.uint8)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--strength", default=1.0, type=float)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".png":
        p.error("choose a different .png output path")
    with Image.open(args.input) as im:
        if im.mode != "RGB" or "transparency" in im.info:
            p.error("supply a final opaque sRGB frame (flatten transparency intentionally first)")
        Image.fromarray(chroma_finish(np.asarray(im), args.strength)).save(args.output)
