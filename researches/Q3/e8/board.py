"""Labelled picture boards for Q3/e8 and Q3/e6."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene import PLACE, SCALE, panels


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default(size)


def drawn(label, size=(520, 460), scale=.8, centre=(230, 90)):
    """A panel of the drawing at the place and size of `scene.picture`."""
    cx, cy, _ = PLACE[label]
    k = scale / SCALE
    m = np.array([[k, 0, centre[0] - cx * k], [0, k, centre[1] - cy * k]])
    return cv2.warpAffine(panels()[label]['rgb'], m, (size[1], size[0]), flags=cv2.INTER_AREA, borderValue=(253, 249, 246))


def board(rows, names, heads, width=1500, left=150):
    """Rows of equal pictures with a name before each row and a title over each column."""
    cell = (width - left) // len(rows[0])
    h = round(cell * rows[0][0].shape[0] / rows[0][0].shape[1])
    im = Image.new('RGB', (left + cell * len(rows[0]), 30 + h * len(rows)), 'white')
    d = ImageDraw.Draw(im)
    for j, text in enumerate(heads):
        d.text((left + cell * (j + .5), 15), text, 'black', font(14), 'mm')
    for i, (row, name) in enumerate(zip(rows, names)):
        d.multiline_text((8, 30 + h * (i + .5)), name, 'black', font(14), 'lm')
        for j, pic in enumerate(row):
            im.paste(Image.fromarray(pic).resize((cell, h), Image.LANCZOS), (left + cell * j, 30 + h * i))
    return im.quantize(256, method=Image.Quantize.MAXCOVERAGE, kmeans=3, dither=Image.Dither.NONE)
