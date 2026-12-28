"""Agent-tuned head rows against rows read off the outlines by a program."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'base' / 'fit'))
from section_rows import extents, mask_extents, rows_from_views, squareness  # noqa: E402

SHEET = 'scratch/willow/inputs/views/head-bald/inferred-neutral-eight-view-v2.png'
TOP, BOTTOM = 70, 460  # sheet rows used: just above the crown to the neck
COLUMNS = {0: (50, 370), 45: (420, 750), 90: (800, 1130)}
EARS = (190, 270)  # rows, after TOP, where ears hide the cheek in the front view
NOSE = (206, 288)  # rows from the nose bridge to the upper lip in the side view
KNOWN_NOSE = (180, 264)  # the same range on the known head


def panel(yaw):
    a = np.asarray(Image.open(ROOT / SHEET).convert('RGB')).astype(int)[TOP:BOTTOM, slice(*COLUMNS[yaw])]
    ink = np.pad(np.abs(a - a[0, 0]).max(2) > 12, ((0, 1), (0, 0)), constant_values=True)
    m = ndi.binary_fill_holes(ink)[:-1]
    label, n = ndi.label(m)
    return label == 1 + int(np.argmax(ndi.sum(m, label, range(1, n + 1))))


def outline_error(rows, mask, yaw, p=.82, skip=None, ridge=None):
    """Two-way outline distance in percent of figure height, after the best sideways shift."""
    y = np.arange(len(mask)).astype(float)
    y = y[(y >= rows[0][0]) & (y <= rows[-1][0])]
    a, b = extents(rows, y, yaw, p, ridge)
    model = np.zeros((len(mask), mask.shape[1] + 200), bool)
    ref = np.pad(mask, ((0, 0), (100, 100)))
    columns = np.arange(model.shape[1])
    best = (np.inf, None)
    for shift in range(100, 100 + mask.shape[1]):  # integer registration only
        model[:] = False
        model[y.astype(int)] = (columns >= (a + shift)[:, None]) & (columns < (b + shift)[:, None])
        miss = int((model ^ ref).sum())
        if miss < best[0]:
            best = (miss, model.copy())
    edge = lambda m: m & ~ndi.binary_erosion(np.pad(m, 1, mode='edge'))[1:-1, 1:-1]
    e, f = edge(ref), edge(best[1])
    if skip:
        e[slice(*skip)] = f[slice(*skip)] = False
    d = np.r_[ndi.distance_transform_edt(~f)[e], ndi.distance_transform_edt(~e)[f]] / np.ptp(np.flatnonzero(mask.any(1))) * 100
    return {'mean': round(float(d.mean()), 3), 'p95': round(float(np.percentile(d, 95)), 3)}


def known_head(scale=1200):
    """Repository's hand-authored Willow head cage as triangles in pixels, y down, +z front."""
    data = ROOT / 'scratch/willow/profile'
    v = np.array(json.loads((data / 'head-cage-vertices.json').read_text()))
    faces = json.loads((data / 'head-cage-topology.json').read_text())['faces']
    v = np.stack([v[:, 0], v[:, 1].max() - v[:, 1], v[:, 2]], 1) * scale + [0, 2, 0]
    return v, np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])


def silhouette(v, tri, yaw, width=560):
    t = np.radians(yaw)
    u = v[:, 0] * np.cos(t) - v[:, 2] * np.sin(t) + width / 2
    im = Image.new('1', (width, int(v[:, 1].max()) + 1))
    d = ImageDraw.Draw(im)
    for f in tri:
        d.polygon([(u[i], v[i, 1]) for i in f], fill=1)
    return ndi.binary_fill_holes(np.asarray(im))


def study():
    agent = json.loads((HERE / 'agent_rows.json').read_text())
    views = {yaw: panel(yaw) for yaw in COLUMNS}

    def score(rows, ridge=None):
        return {str(k): outline_error(rows, m, k, skip=EARS if k == 0 else None, ridge=ridge) for k, m in views.items()}
    sheet = [{'arm': f'agent round {i + 1}', 'rows': len(r), 'views': score(r)} for i, r in enumerate(agent['rounds'])]
    for name, tolerance, nose in (('program, 4 px', 4, ()), ('program, 2 px', 2, ()), ('program, 1 px', 1, ()), ('program, 2 px, nose apart', 2, [NOSE])):
        rows, ridge = rows_from_views(views[0], views[90], [EARS], nose, tolerance)
        sheet.append({'arm': name, 'rows': len(rows), 'views': score(rows, ridge)})
    v, tri = known_head()
    truth = {yaw: silhouette(v, tri, yaw) for yaw in (0, 23, 45, 68, 90, 113, 135, 158)}
    known = []
    for nose in ((), [KNOWN_NOSE]):
        rows, ridge = rows_from_views(truth[0], truth[90], (), nose, 2)
        fitted, _ = squareness(rows, truth[45], 45, ridge)
        known += [{'p': p, 'why': why + (', nose apart' if nose else ''), 'rows': len(rows),
                   'views': {str(k): outline_error(rows, m, k, p, ridge=ridge) for k, m in truth.items()}}
                  for p, why in ((1.0, 'ellipse'), (.82, 'agent default'), (fitted, 'fitted on 45'))]
    return {'sheet': sheet, 'known_head': known}


def figure(path):
    agent = json.loads((HERE / 'agent_rows.json').read_text())['rounds'][-1]
    program = rows_from_views(panel(0), panel(90), [EARS], [NOSE], 2)
    sheet = Image.open(ROOT / SHEET).convert('RGB')
    board = Image.new('RGB', (sum(b - a for a, b in COLUMNS.values()) * 2, 2 * (BOTTOM - TOP + 20)), 'white')
    pen = ImageDraw.Draw(board)
    for j, (name, rows, ridge) in enumerate((('agent, round 3', agent, None), ('program, nose apart', *program))):
        x0 = 0
        for yaw, (a, b) in COLUMNS.items():
            top = j * (BOTTOM - TOP + 20) + 20
            board.paste(sheet.crop((a, TOP, b, BOTTOM)), (x0, top))
            y = np.arange(np.ceil(rows[0][0]), rows[-1][0])
            m = mask_extents(panel(yaw), y)
            e = extents(rows, y, yaw, ridge=ridge)
            shift = np.nanmedian(np.r_[m[0] - e[0], m[1] - e[1]])
            for side in e:
                pen.line([(x0 + u + shift, top + v) for u, v in zip(side, y)], fill=(225, 0, 40), width=2)
            pen.text((x0 + 6, top - 14), f'{name}, {yaw} deg' + (' (not used in tuning)' if yaw == 45 else ''), fill='black')
            x0 += b - a
    board.crop((0, 0, x0, board.height)).quantize(64, Image.Quantize.FASTOCTREE).save(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--figure', type=Path)
    args = ap.parse_args()
    result = study()
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + '\n')
    if args.figure:
        figure(args.figure)
    show = lambda views: '  '.join(f"{k}: {s['mean']:.2f}/{s['p95']:.2f}" for k, s in views.items())
    for r in result['sheet']:
        print(f"{r['arm']:26}{r['rows']:3} rows  {show(r['views'])}")
    for r in result['known_head']:
        print(f"known head, p={r['p']:<5}{r['why']:26}{show(r['views'])}")
