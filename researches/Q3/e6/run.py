"""Q3/e6: which fringe keeps the front drawing and still shows the brow from the side?  See README.md.

    python run.py [output folder]     (about a minute on four cores)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fringe import ARMS, READ, built, painter, pieces, shared, slid, traced, view
from scene import INK, ROOT, head, join, picture, project, raster  # ../e8, on the path through fringe.py
from board import board  # ../e8

NAMES = ('Willow', 'Pilot')
CHIN = {'Willow': 303, 'Pilot': 297}  # crown to chin, the unit of all percentages
TURN = range(0, 91, 3)
GRID, AXIS, K = (260, 420), (230, 40), 2  # picture rows and columns in units, turning axis and crown row, pixels per unit


def brow(name, n=160):
    """The near eyebrow of the front drawing, laid on the head."""
    p = np.array(READ[name]['front']['brow'], float)
    x = np.linspace(p[0, 0], p[-1, 0], n)
    y = np.interp(x, p[:, 0], p[:, 1])
    v, t, _ = head(name)
    hit, w, _ = raster(project(v, 0, 2, (300, 0)), t, (700, 600))
    r, c = np.round(y * 2).astype(int), np.round(x * 2 + 300).astype(int)
    return np.einsum('nk,nkc->nc', w[r, c], v[t[hit[r, c]]])


def look(name, arm, yaw):
    """Lower edge of the hair per unit of width, and the share of the brow that hair leaves free."""
    size, centre = (GRID[0] * K, GRID[1] * K), (AXIS[0] * K, AXIS[1] * K)
    v, t, _ = join([p[1:] for p in pieces(name, arm, yaw)])
    hair = raster(project(v, yaw, K, centre), t, size)[2]
    hv, ht, _ = head(name)
    skin = raster(project(hv, yaw, K, centre), ht, size)[2]
    front = np.isfinite(hair) & (hair > skin)
    row = np.where(front[:(200 + AXIS[1]) * K], np.arange((200 + AXIS[1]) * K)[:, None], -1).max(0)
    edge = (row.reshape(-1, K).max(1) + 1) / K - AXIS[1]
    p = brow(name)
    q = project(p, yaw, K, centre)
    c, r = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
    own = q[:, 2] > skin[r, c] - 6 * K  # not behind the head's own rim
    step = np.abs(np.gradient(q[:, 0])) * own
    return edge, float((step * (hair[r, c] < q[:, 2])).sum() / step.sum()), float(step.sum() / K)


def edge_error(drawn, edge, chin, reach=12):
    """Mean height difference over the drawn width, best over sideways slides, in percent of the crown-to-chin height."""
    drawn = np.array(drawn, float)
    u = np.arange(np.ceil(drawn[0, 0]), drawn[-1, 0])
    y = np.interp(u, drawn[:, 0], drawn[:, 1])
    return min((float(np.abs(edge[(u + s + AXIS[0]).astype(int)] - y).mean() / chin * 100), s) for s in range(-reach, reach + 1))


def drawn_shares(held, length):
    """All brow that is drawn, and the part with skin above and below it, both against the brow's full width at this angle."""
    a, b = held['drawn']
    return round((b - a) / length, 2), round(sum(q - p for p, q in held['skin']) / length, 2)


def points(name, arm):
    """How many points an author places by hand."""
    ls = [*traced()[:7]] if name == 'Willow' else READ[name]['locks']
    ls = {ARMS[2]: ls, ARMS[3]: [l for l in ls if 'temple' in l['name']]}.get(arm, [])
    return sum(len(l['a']) + len(l['b']) for l in ls)


def score(job):
    name, arm, yaw = job
    return look(name, arm, yaw)


def measure(pool):
    out, jobs = {}, [(n, a, y) for n in NAMES for a in ARMS for y in sorted({*TURN, *(h['angle'] for h in READ[n]['held'])})]
    seen = dict(zip(jobs, pool.map(score, jobs, chunksize=8)))
    for name in NAMES:
        held, first = READ[name]['held'], None
        out[name] = {'drawing': {str(h['angle']): dict(zip(('brow drawn', 'brow with skin on both sides'), drawn_shares(h, seen[name, ARMS[0], h['angle']][2]))) for h in held}, 'arms': {}}
        for arm in ARMS:
            front = edge_error(READ[name]['front']['edge'], seen[name, arm, 0][0], CHIN[name])
            errors = {str(h['angle']): edge_error(h['edge'], seen[name, arm, h['angle']][0], CHIN[name]) for h in held}
            shares = [seen[name, arm, y][1] for y in TURN]
            move = 0.
            if arm == ARMS[1]:
                rest = built(name)[arm][0][1]
                at = [slid(name, rest, y)[:, 1] for y in TURN]
                move = max(np.abs(b - a).max() for a, b in zip(at, at[1:])) / CHIN[name] * 100
            own = built(name)[arm]
            r = {'front edge': round(front[0], 2), 'held edge': {k: round(e[0], 2) for k, e in errors.items()}, 'held edge mean': round(float(np.mean([e[0] for e in errors.values()])), 2),
                 'slides': [front[1], *(e[1] for e in errors.values())],
                 'brow seen': {str(y): round(seen[name, arm, y][1], 2) for y in (0, *(h['angle'] for h in held), 90)},
                 'edge jump': round(float(move), 2), 'brow jump': round(float(np.abs(np.diff(shares)).max()), 2), 'triangles': sum(len(p[2]) for p in own), 'pieces': len(own), 'traced points': points(name, arm)}
            first = first or r
            want = {str(h['angle']): .7 * out[name]['drawing'][str(h['angle'])]['brow with skin on both sides'] for h in held[1:]}
            r['passes'] = {'brow at the two side angles': bool(all(r['brow seen'][a] >= w for a, w in want.items())),
                           'edge': bool(r['front edge'] <= 2 and r['held edge mean'] <= first['held edge mean'] + 1), 'no jump': bool(r['edge jump'] <= 1)}
            out[name]['arms'][arm] = r
    return out


def shown(job):
    """One cell of the board; the last row draws the brow over the hair, as the artists do."""
    name, arm, yaw, over = job
    size, scale, centre = (330, 330), .95, (165, 45)
    if arm is None:
        return reference(name, yaw, size, scale, centre)
    ps, n = pieces(name, arm, yaw), len(shared(name)[1])
    paint = {i: p[1] for i, p in enumerate(ps) if p[0] in ('shell', 'strip', 'left', 'right', 'long', 'crown')}
    if arm == ARMS[1]:
        paint[n] = built(name)[arm][0][1]
    im = picture([p[1:] for p in ps], yaw, size, scale, centre, name, drawn=paint, paint=painter(name))[0]
    if over:
        import cv2
        p, skin = brow(name), raster(project(head(name)[0], yaw, 1, centre), head(name)[1], size)[2]
        q = project(p, yaw, scale, centre)
        im = im.copy()
        cv2.polylines(im, [np.round(q[:, :2] * 16).astype(np.int32)], False, INK.tolist(), 2, cv2.LINE_AA, 4)
    return im


def reference(name, yaw, size, scale, centre):
    """The drawing at the same place and size."""
    import cv2
    from PIL import Image
    if name == 'Willow' and yaw not in (0, 90):
        frame = int(next(h for h in READ[name]['held'] if h['angle'] == yaw)['source'].split()[-1])
        video = cv2.VideoCapture(str(ROOT / 'tasks/willow/inputs/turntables/willow-gemini-turntable-silent.mp4'))
        for _ in range(frame + 1):
            im = video.read()[1]
        im, k = im[..., ::-1].copy(), 1.41
    elif name == 'Willow':
        from scene import panels
        im, k = panels()[yaw]['rgb'].copy(), view(name, yaw)[4]
    else:
        im, k = np.asarray(Image.open(ROOT / 'tasks/pilot/inputs/views/head-with-hair/head-eight-view.png').convert('RGB')), 1.
    if yaw in (0, 90):
        cx, cy = view(name, yaw)[2:4]
        if name == 'Pilot':
            cx, cy = cx + (30, 1320)[yaw // 90], cy + (0, 440)[yaw // 90]
    else:
        cx, cy = next(h for h in READ[name]['held'] if h['angle'] == yaw)['axis']
    q = scale / k
    return cv2.warpAffine(im, np.array([[q, 0, centre[0] - cx * q], [0, q, centre[1] - cy * q]]), (size[1], size[0]), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'dist/q3-e6'
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        result = measure(pool)
        cols = [(n, y) for n in NAMES for y in (0, *(h['angle'] for h in READ[n]['held'][1:]))]
        rows = [(None, False), *((a, False) for a in ARMS), (ARMS[2], True)]
        cells = list(pool.map(shown, [(n, a, y, o) for a, o in rows for n, y in cols]))
    text = json.dumps(result, indent=1)
    (out / 'result.json').write_text(text + '\n')
    names = ['drawing', '1 painted\nshell', '2 sliding\nedge', '3 separate\nlocks', '4 strip and\ntemple locks', 'arm 3, brow\ndrawn over\nthe hair']
    board([cells[i:i + len(cols)] for i in range(0, len(cells), len(cols))], names, [f'{n}, {y}°' for n, y in cols], width=1500, left=110).save(out / 'comparison.png', optimize=True)
    for name in NAMES:
        print(name, json.dumps(result[name]['drawing']))
        for arm, r in result[name]['arms'].items():
            print(' ', arm, r)


if __name__ == '__main__':
    main()
