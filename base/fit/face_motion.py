"""Add shape keys to a head that film_head.py made: one blink for each eye and an opening mouth with the jaw.

    python base/fit/face_motion.py head.glb moving.glb --picture look.png  # writes moving.glb and prints the checks
    python base/fit/face_motion.py head.glb moving.glb --clip --mouth .07 --meet .12

It finds the rims of the eyes and the mouth in the file, so it also takes a head that already has ears (ears_from_pictures.py).
The head at rest stays as it is, number by number. `blink.R` is the eye on the left of the picture, as in film_head.py.

- Lids slide over the front of the eye instead of moving straight down. Because a shape key moves every point in a straight line, a lid that only knows its end
  would cut through the round eye half way; it ends a little further out by just that much.
- The jaw turns around a hinge near the ears and takes chin and lower lip along, but not the neck.
- Where triangles would turn over, at the corners of the eyes and under a small mouth, their points are pushed apart.
- The pocket behind the lips opens with them.

What to look at and how much motion is safe: skills/design-to-3d/references/head-face/face-motion.md. Measured in Q4/e13.
"""
import argparse
import json
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'qa')]
from face_openings import _vertex_normals  # noqa: E402
from mesh_report import mesh_report  # noqa: E402
from posed_glb import PosedGLB, join  # noqa: E402


@dataclass
class Amounts:
    """How far things move, in shares of the height from crown to chin."""
    meet: float = .12  # where the lids meet: 0 on the lower lid, 1 on the upper
    lash: float = .022  # skin above the upper lid that keeps its shape, because the lash is painted on it
    lid: float = .075  # above that the skin stretches; it stands still from here on, which must be below the brow
    cheek: float = .08  # the same below the lower lid
    side: float = .05  # and beside the corners, so that the tips of the lash come along
    bow: float = .02  # how much higher the ends of the closed line are than its middle
    gap: float = .0006  # what stays between closed lids, so that they do not cross
    mouth: float = .075  # way of the middle of the lower lip,
    room: float = .5  # but never more than this share of the way to the chin
    upper_lip: float = .02
    chin: float = .025  # way of the chin, part of the lower lip's way
    corners: float = .1  # the mouth gets narrower by this share of its width,
    wide: float = .065  # but a mouth that is drawn very small opens to at least this width
    follow: bool = True  # False: the plain way, everything straight up and down


ROUND = .35  # radius at which the unrolled skin has its true width


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# --- reading the head ------------------------------------------------------------------------


class Skin:
    """Points of the head welded by place, and its openings."""

    def __init__(self, points, triangles):
        self.points, first, weld = np.unique(points.round(6), axis=0, return_index=True, return_inverse=True)
        self.weld = weld.reshape(-1)
        self.points = points[first].astype(float)
        self.triangles = self.weld[triangles]
        t = self.triangles
        self.triangles = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
        self.near = [set() for _ in self.points]
        count = {}
        for f in self.triangles:
            for a, b in zip(f, np.roll(f, -1)):
                self.near[a].add(b), self.near[b].add(a)
                k = (min(a, b), max(a, b))
                count[k] = count.get(k, 0) + 1
        step = {}
        for (a, b), n in count.items():
            if n == 1:
                step.setdefault(a, []).append(b), step.setdefault(b, []).append(a)
        if any(len(v) != 2 for v in step.values()):
            raise ValueError('the head has torn edges; expected three clean openings')
        self.cycles = []
        while step:
            a = next(iter(step))
            loop, back = [a], None
            while True:
                b = next((x for x in step[loop[-1]] if x != back), None)
                back = loop[-1]
                if b == a:
                    break
                loop.append(b)
            for k in loop:
                del step[k]
            self.cycles.append(np.array(loop))

    def opening(self, inner, bands):
        """From the inner edge of a rim out to the skin: [skin edge, ..., inner edge], each in the same order."""
        rings, seen = [inner], set(inner.tolist())
        for _ in range(bands):
            out = np.array(sorted(set().union(*(self.near[k] for k in rings[-1])) - seen))
            if len(out) != len(inner):
                raise ValueError('an opening has no regular rim; build the head with film_head.py')
            cost = np.linalg.norm(self.points[rings[-1]][:, None] - self.points[out][None], axis=2)
            rings.append(out[linear_sum_assignment(cost)[1]])
            seen |= set(out.tolist())
        return rings[::-1]


class Edge:
    """An opening seen from the front: its corners, and the heights of its upper and lower side at any x."""

    def __init__(self, line):
        self.line = line
        a, b = int(line[:, 0].argmin()), int(line[:, 0].argmax())
        n = len(line)
        one = np.arange(a, a + (b - a) % n + 1) % n
        two = np.arange(b, b + (a - b) % n + 1) % n
        if line[one, 1].mean() < line[two, 1].mean():
            one, two = two, one
        self.up, self.low = one, two
        self.left, self.right = line[a], line[b]
        self.is_up = np.zeros(n, bool)
        self.is_up[one] = True

    def height(self, x, side):
        q = self.line[side]
        q = q[np.argsort(q[:, 0])]
        return np.interp(x, q[:, 0], q[:, 1])


def front_of(P, line, walls, room):
    """z of the skin at (x, y) around an opening, carried on smoothly across it."""
    lo, hi = line.min(0)[:2] - room, line.max(0)[:2] + room
    use = np.flatnonzero((P[:, :2] > lo).all(1) & (P[:, :2] < hi).all(1) & (P[:, 2] > line[:, 2].min() - .12))
    use = np.setdiff1d(use, walls)
    order = np.argsort(np.linalg.norm(P[use][:, None, :2] - line[None, :, :2], axis=2).min(1))
    use = use[order[:500]]
    f = RBFInterpolator(P[use][:, :2], P[use][:, 2], smoothing=1e-7)
    return lambda x, y: f(np.stack([x, y], 1))


# --- the motions -----------------------------------------------------------------------------


def closed_line(edge, way):
    """Where the lids meet: a flat bow through the lower part of the opening. The corners of a wide open eye come down to it."""
    middle, half = (edge.left[0] + edge.right[0]) / 2, (edge.right[0] - edge.left[0]) / 2
    x = np.linspace(-.5, .5, 41) * half + middle
    up, low = edge.height(x, edge.up), edge.height(x, edge.low)
    slant = (edge.right[1] - edge.left[1]) / 2 * .6
    s = (x - middle) / half
    base = (low + way.meet * (up - low) - way.bow * s ** 2 - slant * s).mean()

    def line(x):
        s = np.clip((x - middle) / half, -1, 1)
        return base + way.bow * s ** 2 + slant * s
    return line


def unroll(P):
    """(way around the turning axis, height, distance from the axis). A lid that moves down here also follows the side of a head
    that gets narrower towards the jaw."""
    return np.stack([np.arctan2(P[:, 0], P[:, 2]) * ROUND, P[:, 1], np.hypot(P[:, 0], P[:, 2])], 1)


def roll(Q):
    return np.stack([Q[:, 2] * np.sin(Q[:, 0] / ROUND), Q[:, 1], Q[:, 2] * np.cos(Q[:, 0] / ROUND)], 1)


def along(front, a, b):
    """Change of depth on the way from a to b, at most as much as the way: below the chin the skin turns away and has no front."""
    most = np.linalg.norm(b - a, axis=1)
    return np.clip(front(*b.T) - front(*a.T), -most, most)


def calm(flat, triangles, move, fixed, front, least=.15, rounds=600):
    """Where a triangle would be turned over or squeezed to nothing, push its points apart until it keeps a share of its size.
    `flat` are the places seen from the front, `front` gives the depth there; points in `fixed` keep their way."""
    goes = np.any(move != 0, axis=1)
    for _ in range(4):  # with some rows of points around them, which may have to give way
        f = triangles[goes[triangles].any(1)]
        goes[f] = True
    p, free = (flat + move)[:, :2], ~np.isin(np.arange(len(flat)), fixed)

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def area(p):
        return cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    before, start = area(flat[:, :2]), p.copy()
    whole = np.linalg.norm(np.cross(flat[f[:, 1]] - flat[f[:, 0]], flat[f[:, 2]] - flat[f[:, 0]]), axis=1)
    use = (np.abs(before) > np.maximum(.25 * whole, 2e-6)) & free[f].any(1)  # not the underside of the chin
    sign = np.sign(before)

    def longest(p):
        return np.max([np.linalg.norm(p[f[:, a]] - p[f[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    # a triangle whose edge on the lid gets shorter may get smaller by as much
    need = least * np.abs(before) * np.clip(longest(p) / np.maximum(longest(flat[:, :2]), 1e-9), .1, 1)
    for _ in range(rounds):
        short = need - area(p) * sign
        bad = np.flatnonzero(use & (short > 1e-9))
        if not len(bad):
            break
        for k in bad:
            t = f[k]
            q = p[t]
            c = 1.2 * need[k] - cross(q[1] - q[0], q[2] - q[0]) * sign[k]
            if c <= 0:
                continue
            e = np.stack([q[1] - q[2], q[2] - q[0], q[0] - q[1]])
            way = np.stack([e[:, 1], -e[:, 0]], 1) * sign[k] * free[t][:, None]  # how the area grows with each corner
            push = way * c / max((way ** 2).sum(), 1e-8)
            p[t] += push * min(1, .001 / max(np.linalg.norm(push, axis=1).max(), 1e-12))
    pushed = np.flatnonzero((np.abs(p - start) > 0).any(1))
    move = move.copy()
    if len(pushed):
        move[pushed, 2] += along(front, start[pushed], p[pushed])
        move[pushed, :2] = p[pushed] - flat[pushed, :2]
    return move


def blink(skin, rings, way):
    """Way of every point of the head when this eye closes."""
    P = unroll(skin.points)
    rim = P[rings[0]]
    walls = np.concatenate(rings[1:])
    edge = Edge(rim)
    move = np.zeros_like(P)
    front = front_of(P, rim, walls, .10)
    lo, hi = edge.left[0], edge.right[0]
    body = np.setdiff1d(np.flatnonzero((P[:, 0] > lo - way.side) & (P[:, 0] < hi + way.side) & (P[:, 2] > rim[:, 2].min() - .1)
                                       & (np.abs(P[:, 1] - rim[:, 1].mean()) < .25)), walls)
    x, y = P[body, 0], P[body, 1]
    up, low = edge.height(x, edge.up), edge.height(x, edge.low)
    above = y > (up + low) / 2
    where = {k: i for i, k in enumerate(body)}
    for ids, flag in ((rings[0][edge.up], True), (rings[0][edge.low], False)):
        for k in ids:
            above[where[k]] = flag
    corners = [where[rings[0][k]] for k in (edge.up[0], edge.up[-1])]
    line = closed_line(edge, way)(x)
    d = np.where(above, y - up, low - y)
    hold, end = np.where(above, way.lash, .006), np.where(above, way.lid + way.lash, way.cheek)
    beside = np.clip(np.maximum(lo - x, x - hi), 0, None)
    w = (1 - smooth((d - hold) / (end - hold))) * (1 - smooth(beside / way.side))
    between = np.clip((up - low) / .01, 0, 1)  # corners belong to both lids
    goal = line - np.where(above, up, low) + np.where(above, .5, -.5) * way.gap * between
    goal[corners] = (line - up)[corners]
    dy = goal * w
    move[body, 1] = dy
    if way.follow:
        fall = line - up  # both edges end at the same depth, a little in front of the place where the skin would run
        dip = np.clip(front(x, up + fall / 2) - (front(x, up) + front(x, line)) / 2, 0, None)
        move[body, 2] = front(x, y + dy) - front(x, y) + (2 * dip + .002 * np.clip(-fall, 0, .05) / .05) * w
        skin_only = skin.triangles[~np.isin(skin.triangles, walls).any(1)]
        move = calm(P, skin_only, move, rings[0], front)
    # the edge of the lid goes with the skin; closed, both edges slant downwards, so that nothing shows between them
    back = (P[rings[-1]] - rim).mean(0)
    back = back / np.linalg.norm(back) * .65 + [0, -.25, 0]
    for ring in rings[1:]:
        inward = P[ring] - rim
        move[ring] = move[rings[0]]
        if way.follow:
            move[ring] += np.linalg.norm(inward, axis=1)[:, None] * back - inward
    moved = np.any(move != 0, axis=1)
    return np.where(moved[:, None], roll(P + move) - skin.points, 0)


def jaw(skin, rim, way):
    """Way of every point of the head with the jaw, and how much of it belongs to the jaw."""
    P = skin.points
    mouth = rim.mean(0)
    middle = np.abs(P[:, 0]) < .06
    chin = P[middle & (P[:, 1] < mouth[1] - .05) & (P[:, 1] > -1.03)]
    chin = chin[(chin[:, 2] - .5 * chin[:, 1]).argmax()]
    foot = P[P[:, 1] < P[:, 1].min() + 1e-4]
    neck = foot[:, 2].max()
    line = mouth[1] + (1 - np.clip(P[:, 2] / mouth[2], 0, 1)) * .15  # from the hinge down to the mouth
    part = smooth((line - P[:, 1]) / .08) * smooth((P[:, 2] - neck - .01) / (chin[2] - neck - .06))
    if not way.follow:
        return part[:, None] * [0, -way.chin, 0], part
    hinge = np.array([0, mouth[1] + .15, 0])
    turn = way.chin / (chin[2] - hinge[2])
    q = P - hinge
    y, z = q[:, 1] * np.cos(turn) - q[:, 2] * np.sin(turn), q[:, 1] * np.sin(turn) + q[:, 2] * np.cos(turn)
    return part[:, None] * np.stack([np.zeros(len(P)), y - q[:, 1], z - q[:, 2]], 1), part


def wider(half, way):
    return max(1 - way.corners, way.wide / 2 / half)


def mouth_open(skin, rings, way):
    P, rim = skin.points, skin.points[rings[0]]
    walls = np.concatenate(rings[1:])
    edge = Edge(rim)
    move, _ = jaw(skin, rim, way)
    front = front_of(P, rim, walls, .13)
    middle, half = (edge.left[0] + edge.right[0]) / 2, (edge.right[0] - edge.left[0]) / 2
    body = np.setdiff1d(np.flatnonzero((np.abs(P[:, 0] - middle) < half + .10) & (np.abs(P[:, 1] - rim[:, 1].mean()) < .16) & (P[:, 2] > rim[:, 2].min() - .12)), walls)
    x, y = P[body, 0], P[body, 1]
    up, low = edge.height(x, edge.up), edge.height(x, edge.low)
    above = y > (up + low) / 2
    where = {k: i for i, k in enumerate(body)}
    for ids, flag in ((rings[0][edge.up], True), (rings[0][edge.low], False)):
        for k in ids:
            above[where[k]] = flag
    s = np.clip((x - middle) / half, -1, 1)
    bow = (1 - s ** 2) ** .7
    d = np.clip(np.where(above, y - up, low - y), 0, None)
    chin = rim[:, 1].mean() + 1
    w = np.where(above, 1 - smooth(d / .05), 1 - smooth((d - .004) / (.95 * chin)))
    lip, goal = np.where(above, up, low), np.where(above, way.upper_lip, -min(way.mouth, way.room * chin)) * bow
    dy = goal * w
    away = np.hypot(np.clip(np.abs(x - middle) - half, 0, None), d)
    dx = np.clip(x - middle, -half, half) * (wider(half, way) - 1) * (1 - smooth(away / .06))
    if way.follow:
        # the lip slides over the face, and the skin up to the nose and down to the chin follows it less and less
        dz = along(front, np.stack([x, lip], 1), np.stack([x + dx, lip + goal], 1)) * w * (1 - smooth(away / .1))
    else:
        dz = 0 * dx
    move[body] += np.stack([dx, dy, dz], 1)
    if way.follow:
        front_only = skin.triangles[~np.isin(skin.triangles, walls).any(1) & np.isin(skin.triangles, body).all(1)]
        move = calm(P, front_only, move, rings[0], lambda x, y: 0 * x)
    for ring in rings[1:]:
        move[ring] = move[rings[0]]
    return move


def pocket(points, head, move, way):
    """The pocket behind the lips takes its edge from the head and gets deeper."""
    apart, at = cKDTree(head).query(points)
    edge = np.flatnonzero(apart < 2e-5)
    if len(edge) < 12:
        raise ValueError('the mouth does not start at the lips')
    n = len(edge)
    if (edge != np.arange(n)).any() or (len(points) - 1) % n:
        raise ValueError('the mouth pocket is not the one of film_head.py')
    go, out = move[at[:n]], np.zeros_like(points)
    middle = points[:n, 2].mean()
    deep = np.clip((middle - points[:, 2]) / (middle - points[:, 2].min()), 0, 1)
    for k in range((len(points) - 1) // n):
        ring = slice(k * n, k * n + n)
        size = np.ptp(points[ring, 0]) / np.ptp(points[:n, 0])
        out[ring] = go * min(size, 1) if k else go
        out[ring, 2] = (go[:, 2] * (1 - deep[ring]) + go[:, 2].mean() * deep[ring] - .02 * deep[ring]) if k else go[:, 2]
    out[-1] = [0, go[:, 1].mean(), go[:, 2].mean() - .02]
    return out


def motions(parts, way=None):
    """{part: {shape key: way of every vertex}} for the parts {name: (points, triangles)} of a head."""
    way = way or Amounts()
    P, F = parts['head']
    skin = Skin(P, F)
    if len(skin.cycles) != 3:
        raise ValueError(f'expected the rims of two eyes and a mouth, found {len(skin.cycles)} openings')
    mouth = min(skin.cycles, key=lambda c: skin.points[c][:, 1].mean())
    eyes = sorted((c for c in skin.cycles if c is not mouth), key=lambda c: skin.points[c][:, 0].mean())
    out = {f'blink.{n}': blink(skin, skin.opening(c, 2), way) for n, c in zip('RL', eyes)}
    out['mouth.open'] = mouth_open(skin, skin.opening(mouth, 1), way)
    head = {k: v[skin.weld] for k, v in out.items()}
    inside = parts['mouth'][0]
    return {'head': head, 'mouth': {'mouth.open': pocket(inside.astype(float), skin.points, out['mouth.open'], way)}}


# --- the file --------------------------------------------------------------------------------


def arrays(path, plain=True):
    model, out = PosedGLB(path), {}
    for node, k, label, primitive in model.surfaces():
        name = label.split('/')[0]
        if name in ('head', 'mouth'):
            if plain and (k or 'targets' in primitive):
                raise ValueError(f'{name}: expected one plain surface without shape keys')
            if any(x in model.nodes[node] for x in ('matrix', 'translation', 'rotation', 'scale', 'skin')):
                raise ValueError(f'{name}: apply its transform first')
            out[name] = (model.array(primitive['attributes']['POSITION']).astype(float), model.triangles(label, primitive))
    missing = {'head', 'mouth'} - set(out)
    if missing:
        raise ValueError(f'the file has no part called {", ".join(sorted(missing))}; build it with film_head.py')
    return out


def write(source, target, ways, parts, clip=False):
    """Copy the file and add the shape keys, with a short clip that shows them if wanted."""
    raw = Path(source).read_bytes()
    size = struct.unpack('<I', raw[12:16])[0]
    doc, data = json.loads(raw[20:20 + size]), bytearray(raw[28 + size:])
    data = data[:doc['buffers'][0]['byteLength']]

    def number(x, kind, **more):
        data.extend(b'\0' * (-len(data) % 4))
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(data), 'byteLength': x.nbytes})
        data.extend(x.tobytes())
        doc['accessors'].append({'bufferView': len(doc['bufferViews']) - 1, 'componentType': 5126, 'count': x.size if kind == 'SCALAR' else len(x), 'type': kind, **more})
        return len(doc['accessors']) - 1
    channels = []
    times = np.array([0, .5, .58, .66, .78, 1.2, 1.5, 1.8, 2.1, 2.6], '<f4')
    show = {'blink.R': [0, 0, 1, 1, 0, 0, 0, 0, 0, 0], 'mouth.open': [0, 0, 0, 0, 0, 0, 1, .3, 1, 0]}
    show['blink.L'] = show['blink.R']
    for index, node in enumerate(doc['nodes']):
        if node.get('name') not in ways:
            continue
        P, F = parts[node['name']]
        mesh = doc['meshes'][node['mesh']]
        _, first, weld = np.unique(P.round(6), axis=0, return_index=True, return_inverse=True)
        weld = weld.reshape(-1)

        def normals(q):
            return _vertex_normals(q[first], weld[F])[weld]
        rest, targets, names = normals(P), [], []
        for name, move in ways[node['name']].items():
            m = move.astype('<f4')
            targets.append({'POSITION': number(m, 'VEC3', min=m.min(0).tolist(), max=m.max(0).tolist()), 'NORMAL': number((normals(P + move) - rest).astype('<f4'), 'VEC3')})
            names.append(name)
        mesh['primitives'][0]['targets'] = targets
        mesh['weights'] = [0] * len(names)
        mesh.setdefault('extras', {})['targetNames'] = names
        channels.append((index, np.array([show[n] for n in names], '<f4').T))
    if clip:
        t = number(times, 'SCALAR', min=[0.], max=[float(times[-1])])
        doc.setdefault('animations', []).append({
            'name': 'blink and open', 'samplers': [{'input': t, 'output': number(w.ravel(), 'SCALAR'), 'interpolation': 'LINEAR'} for _, w in channels],
            'channels': [{'sampler': k, 'target': {'node': node, 'path': 'weights'}} for k, (node, _) in enumerate(channels)]})
    data.extend(b'\0' * (-len(data) % 4))
    doc['buffers'][0]['byteLength'] = len(data)
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(data), b'BIN\0') + bytes(data)
    Path(target).write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks)


# --- checks ----------------------------------------------------------------------------------


def moved(path, weights):
    """All parts of the file as one mesh, with these shape keys."""
    return join(PosedGLB(path).parts(morphs=weights))[:2]


def sharp(P, F, weld, skip):
    """Edges folded back by more than 170 degrees, without those of the triangles `skip`."""
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    size = np.linalg.norm(n, axis=1)
    ok = (size > 1e-12) & ~skip
    unit, ids, t = n / np.maximum(size, 1e-12)[:, None], np.flatnonzero(ok), np.sort(weld[F][ok][:, [[0, 1], [1, 2], [2, 0]]], axis=2)
    keys, faces = t.reshape(-1, 2), np.repeat(ids, 3)
    order = np.lexsort(keys.T)
    keys, faces = keys[order], faces[order]
    same = np.flatnonzero((keys[1:] == keys[:-1]).all(1))
    return int(((unit[faces[same]] * unit[faces[same + 1]]).sum(1) < np.cos(np.radians(170))).sum())


def steps(path, weights, count=21):
    """Crossings and folds along the way, beyond those of the head at rest, and how far triangles are squeezed. The hidden rims
    of the eyes do not count as folds: in the corner of a closed eye the upper and the lower one lie on each other."""
    rest = moved(path, {})
    base = mesh_report(*rest)
    _, weld = np.unique(rest[0].round(6), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    skin = Skin(*arrays(path, plain=False)['head'])
    mouth = min(skin.cycles, key=lambda c: skin.points[c][:, 1].mean())
    walls = np.concatenate([np.concatenate(skin.opening(c, 2)[1:]) for c in skin.cycles if c is not mouth])
    far, _ = cKDTree(skin.points[walls]).query(rest[0])
    skip = (far < 2e-6)[rest[1]].any(1)
    base['folds'] = sharp(*rest, weld, skip)

    def area(P, F):
        return np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    a0, out = area(*rest), []
    for t in np.linspace(0, 1, count)[1:]:
        P, F = moved(path, {k: float(t * v) for k, v in weights.items()})
        r = mesh_report(P, F)
        ratio = area(P, F)[a0 > 1e-9] / a0[a0 > 1e-9]
        out.append({'at': round(float(t), 3), 'crossings': r['selfCrossings'] - base['selfCrossings'], 'folds': sharp(P, F, weld, skip) - base['folds'],
                    'squeezed below a tenth': int((ratio < .1).sum())})
    return out


TESTS = {'blink': {'blink.R': 1, 'blink.L': 1}, 'mouth': {'mouth.open': 1}, 'both': {'blink.R': 1, 'blink.L': 1, 'mouth.open': 1}}


def make(source, target, way=None, clip=False):
    parts = arrays(source)
    write(source, target, motions(parts, way), parts, clip)


def picture(path):
    """At rest, eyes half and fully closed, mouth half and fully open: from the front, from 45 degrees, and the plain shape from the side."""
    sys.path.insert(0, str(HERE.parent / 'preview'))
    from glb_tiles import render
    states = [{}] + [{'blink.R': t, 'blink.L': t} for t in (.5, 1)] + [{'mouth.open': t} for t in (.5, 1)]
    views = [(0, [0, -.72, 0], .38, 'paint'), (45, [0, -.72, 0], .42, 'paint'), (90, [0, -.75, .25], .3, 'clay')]
    return render({'head': path}, [{'glb': 'head', 'yaw': yaw, 'pitch': 0, 'at': at, 'half': half, 'look': look, 'morphs': m} for yaw, at, half, look in views for m in states], 5, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('head', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--clip', action='store_true', help='add a short clip that shows the motions')
    parser.add_argument('--picture', type=Path, help='save a sheet of small views; needs Node packages and Chrome or Chromium')
    for name in ('meet', 'lash', 'lid', 'mouth', 'room', 'upper_lip', 'chin', 'corners'):
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=getattr(Amounts, name))
    args = parser.parse_args()
    way = Amounts(**{k: getattr(args, k) for k in ('meet', 'lash', 'lid', 'mouth', 'room', 'upper_lip', 'chin', 'corners')})
    make(args.head, args.output, way, args.clip)
    bad = False
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(steps, [args.output] * 3, TESTS.values()))
    for name, rows in zip(TESTS, results):
        found = [r for r in rows if r['crossings'] > 0 or r['folds'] > 0]
        bad |= bool(found)
        print(f'{"LOOK " if found else "ok   "} {name}: ' + (f'new crossings or folds at {[r["at"] for r in found]}, worst {max(r["crossings"] for r in found)} and {max(r["folds"] for r in found)}'
                                                          if found else 'no new crossings or folds in 20 steps'))
    if args.picture:
        picture(args.output).save(args.picture)
    print('now look at the result yourself: from the front, 45 degrees and, in plain shading, exactly from the side')
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    main()
