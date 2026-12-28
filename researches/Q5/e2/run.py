"""Run the opposite-view mirror check on every pair listed in panels.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'base' / 'qa'))
from opposite_views import check, crop_panel  # noqa: E402


def load(sheet, view):
    im = Image.open(ROOT / view.get('image', sheet.get('image', '')))
    if 'box' not in view:  # control renders are already masks
        return np.asarray(im.convert('L')) > 127
    return crop_panel(im, view['box'])


def run():
    return [{'sheet': s['id'], 'pair': p['id'], **check(*(load(s, v) for v in p['views']), s['head_zone'])}
            for s in json.loads((HERE / 'panels.json').read_text())['sheets'] for p in s['pairs']]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    rows = run()
    if args.output:
        args.output.write_text('[\n' + ',\n'.join(map(json.dumps, rows)) + '\n]\n')
    for r in rows:
        p, w = r['part'], r['whole']
        print(f"{r['sheet']:22}{r['pair']:9} whole: {w['verdict']:11}{w['mirrored_iou']:.3f} {w['direct_iou']:.3f}"
              f"   crown part: {p['verdict']:11}{p.get('mirrored_iou', '')!s:6}{p.get('direct_iou', '')}")
