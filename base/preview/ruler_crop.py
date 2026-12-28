"""Enlarge a part of a picture and draw numbered lines over it, to read [column, row] of points by eye.

    python base/preview/ruler_crop.py side.png look.png                      # the whole picture
    python base/preview/ruler_crop.py side.png look.png 250 260 390 430      # left, top, right, bottom

The numbers are pixels of the original picture, so they can go straight into a marks file.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def ruler_crop(picture, box=None, size=1000):
    """The part `box` of a picture, `size` pixels on its longer side, with about ten numbered lines each way."""
    picture = picture.convert('RGB')
    x0, y0, x1, y1 = box or (0, 0, *picture.size)
    k = size / max(x1 - x0, y1 - y0)
    step = next(s * 10 ** n for n in range(6) for s in (1, 2, 5) if s * 10 ** n * k >= 60)
    big = picture.crop((x0, y0, x1, y1)).resize((round((x1 - x0) * k), round((y1 - y0) * k)), Image.LANCZOS)
    out = Image.new('RGB', (big.width + 40, big.height + 20), 'white')
    out.paste(big, (40, 20))
    d = ImageDraw.Draw(out, 'RGBA')
    for c in range(-(-x0 // step) * step, x1, step):
        x = 40 + (c + .5 - x0) * k  # the middle of a pixel has whole numbers
        d.line((x, 20, x, out.height), fill=(0, 90, 255, 110))
        d.text((x - 9, 4), str(c), fill='black')
    for r in range(-(-y0 // step) * step, y1, step):
        y = 20 + (r + .5 - y0) * k
        d.line((40, y, out.width, y), fill=(0, 90, 255, 110))
        d.text((4, y - 6), str(r), fill='black')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('picture', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('box', type=int, nargs='*', help='left top right bottom')
    args = ap.parse_args()
    if len(args.box) not in (0, 4):
        ap.error('the box needs four numbers: left top right bottom')
    ruler_crop(Image.open(args.picture), args.box or None).save(args.output)
