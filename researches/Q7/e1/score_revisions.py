"""Score archived revisions of one agent-built character against its AI sheet.

Every revision is rendered as an orthographic silhouette in the same rest pose
(masks/rN.png holds front, oblique, side and back, 424 x 920 px each). Each
revision gets one scale (its own front height, cowlick excluded) and each view
one horizontal shift, so size and placement are not counted as shape error.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'base' / 'qa'))
from opposite_views import foreground  # noqa: E402
from panel_check import HEIGHT, align, canvas, crown_to_sole, resize, score  # noqa: E402

SHEET = 'tasks/willow/inputs/views/body/full-body-four-view.png'
BOXES = {'front': (.02, .265), 'oblique': (.27, .51), 'side': (.51, .69), 'back': (.73, 1.0)}
SHOWN = (2, 3, 5, 8, 9)  # revisions drawn in the figure


def difference(ref, model):
    """Palette tile: 1 shared, 2 sheet only, 3 model only."""
    a = (ref & model) * 1 + (ref & ~model) * 2 + (model & ~ref) * 3
    return Image.fromarray(a.astype(np.uint8)).resize((300, 284), Image.Resampling.NEAREST)


def run(figure=None):
    im = Image.open(ROOT / SHEET).convert('RGB')
    w, h = im.size
    raw = {k: foreground(im.crop((round(a * w), 0, round(b * w), h))) for k, (a, b) in BOXES.items()}
    top, sole = crown_to_sole(raw['front'])
    ref = {k: canvas(resize(m, HEIGHT / (sole - top))) for k, m in raw.items()}
    rows, tiles = [], []
    for r in range(1, 10):
        strip = np.asarray(Image.open(HERE / 'masks' / f'r{r}.png').convert('L')) > 127
        views = {k: strip[:, i * 424:(i + 1) * 424] for i, k in enumerate(BOXES)}
        top, sole = crown_to_sole(views['front'])
        fitted = {k: align(ref[k], canvas(resize(m, HEIGHT / (sole - top)))) for k, m in views.items()}
        s = {k: score(ref[k], m) for k, m in fitted.items()}
        if r in SHOWN:
            tiles.append([difference(ref[k], m) for k, m in fitted.items()])
        rows.append({'revision': r, 'views': s, 'mean_iou': round(float(np.mean([v['iou'] for v in s.values()])), 4),
                     'mean_contour_median_pct_height': round(float(np.mean([v['contour_median_pct_height'] for v in s.values()])), 2)})
    if figure:
        board = Image.new('P', (60 + 300 * len(BOXES), 22 + 285 * len(SHOWN)))
        board.putpalette([255, 255, 255, 205, 205, 205, 214, 60, 60, 40, 130, 200, 0, 0, 0])
        pen = ImageDraw.Draw(board)
        for i, k in enumerate(BOXES):
            pen.text((190 + 300 * i, 6), k, fill=4)
        for j, row in enumerate(tiles):
            pen.text((22, 162 + 285 * j), f'r{SHOWN[j]}', fill=4)
            for i, tile in enumerate(row):
                board.paste(tile, (60 + 300 * i, 22 + 285 * j))
        board.save(figure)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--output', type=Path)
    ap.add_argument('--figure', type=Path)
    args = ap.parse_args()
    rows = run(args.figure)
    if args.output:
        args.output.write_text('[\n' + ',\n'.join(map(json.dumps, rows)) + '\n]\n')
    for r in rows:
        print(f"r{r['revision']} mean IoU {r['mean_iou']:.3f}  median contour {r['mean_contour_median_pct_height']:.2f}% H  "
              + '  '.join(f"{k} {v['iou']:.3f}/{v['contour_p95_pct_height']:.1f}" for k, v in r['views'].items()))
