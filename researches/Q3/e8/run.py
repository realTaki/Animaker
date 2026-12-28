"""Q3/e8: one big hair sheet against separate locks, on one head and one drawing.  See README.md for the protocol."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import hair
from board import board, drawn
from scene import CHECK, CHIN, FITTED, PLACE, ROOT, SCALE, UNTOUCHED, head, join, outline_error, panels, picture, project, raster, tips, unit, vertex_normals, Shape
from strict_crossing_gate import penetrating  # base/qa, on the path through scene.py


def seen(pieces, label):
    """What a panel's camera sees of the hair, in panel pixels: hair mask, inner lines and piece numbers."""
    k = 2
    cx, cy, yaw = PLACE[label]
    hv, ht, _ = head()
    v, t, part = join([(hv, ht), *pieces])
    shape = panels()[label]['hair'].shape
    hit, w, near = raster(project(v, yaw, SCALE * k, (cx * k, cy * k)), t, (shape[0] * k, shape[1] * k))
    who = np.where(hit >= 0, part[np.maximum(hit, 0)], -1)
    n = unit(np.einsum('hwk,hwkc->hwc', w, vertex_normals(v, t)[t[np.maximum(hit, 0)]]))
    line = np.zeros(hit.shape, bool)
    for ax in (0, 1):
        d = np.abs(near - np.roll(near, 1, ax))
        d[~np.isfinite(d)] = 0
        both = (who > 0) & (np.roll(who, 1, ax) > 0)
        line |= both & (((who != np.roll(who, 1, ax)) & (d > 1.5 * k)) | (d > 7 * SCALE * k) | (np.abs((n * np.roll(n, 1, ax)).sum(-1)) < .35))
    mask = who > 0
    mask = ndi.binary_fill_holes(mask | (who == 0)) & (who != 0)
    small = lambda m: m.reshape(shape[0], k, shape[1], k).sum((1, 3))
    return small(mask) >= 2, small(line) >= 1, who


def ignored(label):
    """Pixels where the drawing shows neck or clothes, which this head does not have, and the picture's edge."""
    d = panels()[label]
    out = d['body'].copy()
    out[:int(PLACE[label][1] + 285 * SCALE)] = False
    out = ndi.binary_dilation(out, iterations=3)
    out[-3:] = True
    return out


def thin(m):
    """Zhang and Suen's thinning: lines one pixel wide, so that a thick and a fine pen count alike."""
    m = np.pad(m, 1).astype(np.uint8)
    while True:
        before = m.sum()
        for odd in (0, 1):
            n = [np.roll(m, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            count = sum(n)
            turns = sum((n[i] == 0) & (n[(i + 1) % 8] == 1) for i in range(8))
            a, b = (n[0] * n[2] * n[4], n[2] * n[4] * n[6]) if not odd else (n[0] * n[2] * n[6], n[0] * n[4] * n[6])
            m[(m == 1) & (count >= 2) & (count <= 6) & (turns == 1) & (a == 0) & (b == 0)] = 0
        if m.sum() == before:
            return m[1:-1, 1:-1] > 0


def inner(line, mask, skip):
    """Length of ink inside the hair, per root of the hair's area."""
    deep = ndi.binary_erosion(mask, iterations=4) & ~skip
    return float(thin(line & deep).sum() / np.sqrt(max((mask & ~skip).sum(), 1)))


def score(pieces, labels):
    """Outline, tips and inner lines of one arm on some panels."""
    out = {}
    for label in labels:
        mask, line, _ = seen(pieces, label)
        skip = ignored(label)
        e, dx, dy = outline_error(panels()[label]['hair'], mask, skip)
        out[label] = {'outline': round(float(e / SCALE / CHIN * 100), 2), 'slide': [dx, dy], 'tips': len(tips(mask & ~skip, near(skip))), 'lines': round(inner(line, mask, skip), 2)}
    return out


def near(skip):
    return ndi.binary_dilation(skip, iterations=5)


def drawing(labels):
    out = {}
    for label in labels:
        d, skip = panels()[label], ignored(label)
        out[label] = {'tips': len(tips(d['hair'] & ~skip, near(skip))), 'lines': round(inner(d['ink'], d['hair'], skip), 2)}
    return out


# --- crossings -----------------------------------------------------------------------

def crossings(pieces, others=None):
    """Triangle pairs that strictly pass through each other, between different pieces, and how many pairs of pieces.
    With `others`, only pairs of one piece and one of the others count. The test itself is base/qa's."""
    v, t, part = join([p[-2:] for p in pieces])
    if others is not None:
        w, u, _ = join([p[-2:] for p in others])
        v, t, part = np.vstack([v, w]), np.vstack([t, u + len(v)]), np.r_[np.zeros(len(t), int), np.ones(len(u), int)]
    p = v[t]
    lo, hi, mid = p.min(1), p.max(1), p.mean(1)
    r = np.linalg.norm(p - mid[:, None], axis=2).max(1)
    # every pair is found from its larger triangle, in small batches
    rank = np.empty(len(r), int)
    rank[np.argsort(r, kind='stable')] = np.arange(len(r))
    tree, found = cKDTree(mid), []
    for i in np.array_split(np.argsort(r), max(1, len(r) // 1500)):
        near_by = tree.query_ball_point(mid[i], 2 * r[i])
        a = np.repeat(i, [len(n) for n in near_by])
        b = np.fromiter((j for n in near_by for j in n), int, len(a))
        ok = (rank[a] > rank[b]) & (part[a] != part[b])
        a, b = a[ok], b[ok]
        ok = (hi[a] >= lo[b]).all(1) & (hi[b] >= lo[a]).all(1)
        a, b = a[ok], b[ok]
        ok = penetrating(p[a], p[b]) | penetrating(p[b], p[a])
        found.append(np.c_[a[ok], b[ok]])
    a, b = np.vstack(found).T
    kinds = np.unique(np.sort(np.c_[part[a], part[b]], axis=1), axis=0)
    return {'triangles': len(a), 'below_the_crown': int(((mid[a, 1] > 40) & (mid[b, 1] > 40)).sum()), 'pieces': len(kinds)}


# --- how many locks ---------------------------------------------------------------------

def lone(job):
    """The pixels of each view that one lock covers on the bare head."""
    piece, labels = job
    return [seen([piece], label)[0] for label in labels]


def fill_up(pieces, base, pool):
    """Greedy order by missing pixels on the fitted panels, and the check error after every lock."""
    labels = FITTED + CHECK
    masks = pool.map(lone, [((v, t), labels) for _, v, t in pieces])
    now = lone((base, labels))
    skip, want = [ignored(k) for k in labels], [panels()[k]['hair'] for k in labels]
    order, error, left = [], [], list(range(len(pieces)))
    while left:
        gain = [sum(int((m[k] & ~now[k] & ~skip[k] & want[k]).sum()) - int((m[k] & ~now[k] & ~skip[k] & ~want[k]).sum()) for k in range(4)) for m in (masks[i] for i in left)]
        i = left.pop(int(np.argmax(gain)))
        order.append(i)
        now = [a | b for a, b in zip(now, masks[i])]
        error.append([float(outline_error(want[k], now[k], skip[k])[0] / SCALE / CHIN * 100) for k in (4, 5)])
    mean = np.mean(error, 1)
    enough = next((n for n in range(1, len(order) + 1) if mean[n - 1] - mean[min(n + 7, len(order) - 1)] < .1), len(order))
    return order, mean.round(2).tolist(), enough


# --- the whole run -----------------------------------------------------------------------

SHOWN = (0, 45, 90, 135, 180)
STILL, MOVING = (30, 120, 200, 300), ((2, 0), (5, 60), (9, 150), (13, 270))  # (moment, yaw)


def arms(pool):
    """Every arm at rest and in the turn, with the number of locks that the check panels ask for."""
    shape = Shape()
    full = hair.locks(shape)
    order, error, enough = fill_up(full, hair.liner(), pool)
    chosen = sorted(order[:enough])
    solved, info = hair.solver()
    rest = {'sheet': hair.sheet(shape), 'locks': [full[i] for i in chosen], 'layout': hair.layout(), 'solver': solved}
    turn = {'sheet': hair.swing(rest['sheet'], hair.sheet_chains(shape), False), 'locks': hair.swing(rest['locks'], hair.lock_chains(shape, chosen), True),
            'locks on 26 chains': hair.swing(rest['locks'], hair.sheet_chains(shape), False)}
    return rest, turn, {'traced': len(full), 'enough': enough, 'order': [full[i][0] for i in order], 'check_error': error, 'solver': info}


def draw(job):
    pieces, yaw, painted = job
    shared = [hair.liner(), hair.cowlick()]
    return picture(shared + [(v, t) for _, v, t in pieces], yaw, drawn=painted)[0]


def blind(rest, turn, out, pool, seed=20261230):
    """Sixteen shuffled pairs. The key goes into its own file."""
    jobs, views = [], [('still', None, y) for y in STILL] + [('turn', m, y) for m, y in MOVING]
    paint = {k + 2: v for k, (_, v, _) in enumerate(rest['sheet'])}
    for painted in (False, True):
        for _, m, y in views:
            for arm in ('sheet', 'locks'):
                jobs.append((rest[arm] if m is None else turn[arm][0][m], y, paint if painted and arm == 'sheet' else None))
    pics = pool.map(draw, jobs)
    order = np.random.default_rng(seed).permutation(16)
    swap = np.random.default_rng(seed + 1).integers(0, 2, 16)
    key = []
    for n, k in enumerate(order):
        pair = pics[2 * k:2 * k + 2][::-1 if swap[n] else 1]
        Image.fromarray(np.hstack(pair)).save(out / f'pair-{n + 1:02d}.png')
        key.append({'pair': n + 1, 'left': 'locks' if swap[n] else 'sheet', 'painted': bool(k >= 8), 'view': views[k % 8]})
    (out / 'key.json').write_text(json.dumps(key))
    return pics


def count(rest, turn, i):
    """Crossings of one arm at rest (i None) or at one moment of the turn."""
    pieces = rest if i is None else turn[i]
    v = head()[0].reshape(240, 360, 3)[::6, ::6]  # a coarser skull is enough here
    n, m = v.shape[:2]
    a, b = np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij')
    a, b = a * m + b, a * m + (b + 1) % m
    skull = v.reshape(-1, 3), np.concatenate([np.stack([a, b, b + m], -1), np.stack([a, b + m, a + m], -1)]).reshape(-1, 3)
    return crossings(pieces), crossings(pieces, [skull])


def main(out):
    with Pool(4) as pool:
        rest, turn, info = arms(pool)
        jobs = [(rest[a.split(' on ')[0]], turn[a][0], i) for a in turn for i in (None, *range(16))]
        crossed = pool.starmap(count, jobs)
        still = pool.starmap(count, [(rest[a], None, None) for a in ('layout', 'solver')])
        base = hair.liner()
        labels = FITTED + CHECK + UNTOUCHED
        scored = pool.starmap(score, [([base] + [(v, t) for _, v, t in rest[a]], (k,)) for a in rest for k in labels])
        blind(rest, turn, out, pool)
        paint = {k + 2: v for k, (_, v, _) in enumerate(rest['sheet'])}
        rows = [('sheet', None), ('sheet', paint), ('locks', None), ('layout', None), ('solver', None)]
        pics = pool.map(draw, [(rest[a], PLACE[k][2], p) for a, p in rows for k in SHOWN])
    result = {'locks': info, 'drawing': drawing(labels), 'arms': {}}
    for n, a in enumerate(rest):
        s = {k: v for one in scored[n * len(labels):(n + 1) * len(labels)] for k, v in one.items()}
        mean = lambda ks, what: round(float(np.mean([s[k][what] for k in ks])), 2)
        result['arms'][a] = {'pieces': len(rest[a]), 'triangles': sum(len(t) for _, _, t in rest[a]), 'panels': s,
                             **{g: {w: mean(ks, w) for w in ('outline', 'tips', 'lines')} for g, ks in (('fitted', FITTED), ('check', CHECK), ('untouched', UNTOUCHED))}}
    for n, a in enumerate(turn):
        c = crossed[17 * n:17 * n + 17]
        result['arms'].setdefault(a, {}).update({'crossings': {'rest': c[0][0], 'turn': max((x[0] for x in c[1:]), key=lambda x: x['triangles']), 'head_rest': c[0][1]['triangles'], 'head_turn': max(x[1]['triangles'] for x in c[1:])}})
    for a, c in zip(('layout', 'solver'), still):
        result['arms'][a]['crossings'] = {'rest': c[0], 'head_rest': c[1]['triangles']}
    key, judged = json.loads((out / 'key.json').read_text()), json.loads((hair.HERE / 'judge.json').read_text())['better']
    for painted in (False, True):
        result['blind, painted sheet' if painted else 'blind, plain'] = {'locks': sum((k['left'] == 'locks') == (b == 'left') for k, b in zip(key, judged) if k['painted'] == painted), 'of': 8}
    n = len(SHOWN)
    rows = [[drawn(k) for k in SHOWN]] + [pics[i:i + n] for i in range(0, len(pics), n)]
    names = ['drawing', '1 sheet', '1 sheet,\npainted lines', '2b separate\nlocks', '2a hair-layout\nas it comes', '3 solver of\nQ3/e4']
    return result, board(rows, names, [f'{PLACE[k][2]:g}°' + (', untouched' if k in UNTOUCHED else ', fitted' if k in FITTED else '') for k in SHOWN])


def cost(order):
    """Milliseconds per frame, one thread, nothing else running."""
    shape = Shape()
    names = [l['name'] for l in hair.traced()]
    chosen = sorted(names.index(n) for n in order['order'][:order['enough']])
    s, l = hair.sheet(shape), hair.locks(shape, chosen)
    out = {}
    for name, a in (('sheet', (s, hair.sheet_chains(shape), False)), ('locks', (l, hair.lock_chains(shape, chosen), True)), ('locks on 26 chains', (l, hair.sheet_chains(shape), False))):
        _, simulate, move = hair.swing(*a)
        out[name] = {'simulate': round(simulate, 3), 'move': round(move, 3), 'total': round(simulate + move, 2)}
    return out


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'dist/q3-e8'
    out.mkdir(parents=True, exist_ok=True)
    result, picture_board = main(out)
    result['milliseconds'] = cost(result['locks'])
    (hair.HERE / 'result.json').write_text(json.dumps(result, separators=(',', ':')).replace('},', '},\n') + '\n')
    picture_board.save(hair.HERE / 'comparison.png', optimize=True)
