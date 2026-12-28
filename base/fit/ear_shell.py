"""Grow a real ear out of any head surface from three loops traced in one side picture.

`outer`   the outline of the ear, `hollow` the inner edge of its rolled rim, `bowl` the deep part next to the ear canal: closed
loops of (y, z) in head coordinates (x sideways, y down, z to the front). `reach(y)` is how far the ear stands out in the
front picture. The back of the ear, which no level picture measures, is a guess set by `Style`.

The ear is one strip of rings: root on the head, back, edge, rim, hollow, bowl. The root is projected onto the given
triangles along x, the triangles below it are cut out and the gap is sewn, so nothing depends on vertex numbers of the head.
See researches/Q2/e14 for measurements; ear_paint.py colours the result and writes the file.

    points, triangles, part = add_ears(v, tri, lambda v, t: ear_rings(v, t, outer, hollow, bowl, reach))
"""
from dataclasses import dataclass

import numpy as np

AROUND = 48


@dataclass
class Style:
    """Lengths are parts of the height of the ear."""
    root_width: float = .65   # how much of the ear, from its front edge, is attached to the head
    thickness: float = .07    # of the rim
    roll: float = .04         # height of the rolled rim above the plate
    hollow: float = .03       # depth between rim and bowl
    bowl: float = .13         # depth of the bowl
    root_height: float = .8   # of the attached part, as a part of the height of the ear


def radii(loop, centre, around=AROUND):
    """Distance of a closed loop from the centre at even angles, starting at the top: furthest crossing, so small folds are skipped."""
    p = np.asarray(loop, float) - centre
    q = np.roll(p, -1, 0)
    out = []
    for d in directions(around):
        n = np.array([-d[1], d[0]])
        s, t = p @ n, q @ n
        k = np.flatnonzero(s * t <= 0)
        m = np.divide(s[k], s[k] - t[k], out=np.zeros(len(k)), where=s[k] != t[k])
        out.append(((p[k] * (1 - m[:, None]) + q[k] * m[:, None]) @ d).max(initial=0))
    if min(out) <= 0:
        raise ValueError('the middle of the ear must lie inside every loop')
    return np.array(out)


def directions(around):
    a = np.arange(around) / around * 2 * np.pi
    return np.stack([-np.cos(a), np.sin(a)], 1)  # y points down; the second quarter faces the front


def even(r, times=2):
    """Smooth a closed row of numbers."""
    for _ in range(times):
        r = .5 * r + .25 * (np.roll(r, 1) + np.roll(r, -1))
    return r


def widest(ring, levels):
    """Largest x of a closed ring of (x, y, z) at each height."""
    a, b = ring[:, None, :2], np.roll(ring, -1, 0)[:, None, :2]
    t = np.clip((levels - a[..., 1]) / np.where(a[..., 1] == b[..., 1], 1e-9, b[..., 1] - a[..., 1]), -1, 2)
    x = a[..., 0] + t * (b[..., 0] - a[..., 0])
    return np.where((t >= 0) & (t <= 1), x, -np.inf).max(0)


def side_of(v, tri, at):
    """Outermost x > 0 of the triangles at each (y, z); NaN beside the head."""
    a, b, c = (v[tri[:, k]][:, 1:] for k in range(3))
    x = v[tri][:, :, 0]
    e, f = b - a, c - a
    area = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    ok = (np.abs(area) > 1e-9) & (x.max(1) > 0)
    a, e, f, area, x = a[ok], e[ok], f[ok], area[ok], x[ok]
    out = []
    for p in np.atleast_2d(at):
        d = p - a
        m, n = (d[:, 0] * f[:, 1] - d[:, 1] * f[:, 0]) / area, (e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / area
        hit = (m >= -1e-7) & (n >= -1e-7) & (m + n <= 1 + 1e-7)
        out.append((x[hit, 0] * (1 - m[hit] - n[hit]) + x[hit, 1] * m[hit] + x[hit, 2] * n[hit]).max(initial=-np.inf))
    out = np.array(out)
    return np.where(np.isfinite(out), out, np.nan)


def ear_rings(v, tri, outer, hollow, bowl, reach, style=Style(), around=AROUND):
    """Rings [rings, around, 3] for the ear at x > 0, from the root on the head to the middle of the bowl."""
    outer = np.asarray(outer, float)
    middle = (outer.min(0) + outer.max(0)) / 2 + [0, .12 * np.ptp(outer[:, 1])]
    rays = directions(around)
    # all rings share one centre and shrink towards it, so that the front of the ear cannot fold over itself
    r_outer = even(radii(outer, middle, around), 1)
    r_hollow = np.minimum(even(radii(hollow, middle, around), 1), .9 * r_outer)
    r_bowl = np.minimum(even(radii(bowl, middle, around)), .85 * r_hollow)
    C, W, B = (middle + rays * r[:, None] for r in (r_outer, r_hollow, r_bowl))
    deep = np.mean(bowl, 0) * .5 + middle * .5
    (top, back), (bottom, front) = C.min(0), C.max(0)
    size, width = bottom - top, front - back

    # hinge: the straight front edge of the ear, from the cheek beside its upper third to the cheek beside its lobe
    y = np.linspace(top + .15 * size, bottom - .06 * size, 25)
    face, rear = (C[C[:, 1] > middle[1]], C[C[:, 1] <= middle[1]])
    ends = [np.interp(y, *q[np.argsort(q[:, 0])].T) for q in (face, rear)]
    slant, start = np.polyfit(y, ends[0], 1)

    def hinge(y):
        return slant * y + start

    def head(p):
        return side_of(v, tri, p)
    # how fast the ear swings out behind the hinge, as a smooth curve over the height, from the front picture
    span = hinge(y) - ends[1]
    goal = reach(y)
    swing = np.polyfit(y, (goal - head(np.c_[y, hinge(y)])) / span, 3, w=span)

    def plate(p):
        h = np.clip(p[:, 0], y[0], y[-1])
        return head(np.c_[p[:, 0], hinge(p[:, 0])]) + np.maximum(np.polyval(swing, h), 0) * np.maximum(hinge(p[:, 0]) - p[:, 1], 0)

    def free(p):
        """0 where the ear runs into the cheek, 1 where it stands free."""
        t = np.clip((hinge(p[:, 0]) - p[:, 1]) / (.35 * width), 0, 1)
        return t * t * (3 - 2 * t)

    def ring(p, up):
        return np.c_[plate(p) + up * size * free(p), p]
    # The front of the root lies outside the outline, so skin runs from the cheek into the ear. Its back lies under the ear.
    g = free(C)
    low = np.where(rays[:, 1] < 0, (middle[1] - front + style.root_width * width) / np.maximum(-rays[:, 1], 1e-9), np.inf)
    under = np.minimum(style.root_height * r_outer, low)
    r_root = even(1.08 * r_outer * (1 - g) + under * g, 3)
    r_root = even(np.where(g < .5, np.maximum(r_root, 1.07 * r_outer), r_root), 2)
    g = g[:, None]
    R, wider = (middle + rays * r[:, None] for r in (r_root, even(r_root) + .07 * size))
    root, collar = (np.c_[head(p), p] for p in (R, wider))
    crest = [(0, 0), (.2, style.roll * .8), (.5, style.roll), (.8, style.roll * .4)]
    for _ in range(3):  # the rolled rim, not the plate, has to end where the front picture says
        far = np.max([widest(ring(C + (W - C) * t, up), y) for t, up in crest], 0)
        swing = swing + np.polyfit(y, (goal - far) / span, 3, w=span)
    rim = ring(C, 0)
    behind = np.c_[plate(C) - style.thickness * size * g[:, 0], C + (middle - C) * .05 * g + (R - C) * .4 * (1 - g)]
    neck = root * .5 + behind * .5
    rings = [collar, root, neck, behind, rim, *(ring(C + (W - C) * t, up) for t, up in crest[1:]),
             ring(W, -style.hollow), ring((W + B) / 2, -style.hollow * 1.2), ring(B, -style.hollow * 1.6),
             ring(deep + (B - deep) * .8, -style.bowl * .85), ring(deep + (B - deep) * .4, -style.bowl)]
    # smallest distance of each ring from the head; too little at the neck and behind gives folds of nearly 180 degrees
    lowest = [0, 0, .022, .03, .04, .065, .07, .055, .035, .03, .025, .018, .014]
    for q, gap in zip(rings[2:], lowest[2:]):  # nothing but the root may touch the head
        q[:, 0] = np.maximum(q[:, 0], head(q[:, 1:]) + gap * size)
    for _ in range(4):  # nor may the strips between two rings, where the head bulges
        for p, q, fixed in zip(rings[1:], rings[2:], [True] + [False] * 20):
            for t in (.25, .5, .75):
                m = p * (1 - t) + q * t
                need = np.maximum(head(m[:, 1:]) + .004 * size * min(1, 2 * t) - m[:, 0], 0)
                q[:, 0] += need / (t if fixed else 1)
                if not fixed:
                    p[:, 0] += need
    return np.array(rings)


def strip(rings, first=0):
    """Triangles of a closed strip of rings plus a cap at the last one; the cap centre is the last point."""
    m, n = rings.shape[:2]
    k = first + np.arange(m * n).reshape(m, n)
    a, b, c, d = k[:-1], np.roll(k, -1, 1)[:-1], np.roll(k, -1, 1)[1:], k[1:]
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    last, mid = k[-1], first + m * n
    faces = np.concatenate([faces, np.stack([last, np.roll(last, -1), np.full(n, mid)], -1)])
    return np.concatenate([rings.reshape(-1, 3), rings[-1].mean(0)[None]]), faces


def inside_loop(points, loop):
    """True for each (y, z) inside the closed loop."""
    a, b = loop, np.roll(loop, -1, 0)
    y, z = points[:, None, 0], points[:, None, 1]
    cross = (a[None, :, 0] > y) != (b[None, :, 0] > y)
    at = a[None, :, 1] + (y - a[None, :, 0]) * (b - a)[None, :, 1] / np.where((b - a)[None, :, 0] == 0, 1e-12, (b - a)[None, :, 0])
    return (cross & (z < at)).sum(1) % 2 == 1


def cut(v, tri, loop, margin=1.03):
    """Remove the triangles on the side x > 0 that touch the loop; returns the kept triangles and the edge of the hole in order."""
    wide = loop.mean(0) + (loop - loop.mean(0)) * margin
    dense = np.concatenate([wide + (np.roll(wide, -1, 0) - wide) * t for t in np.linspace(0, 1, 8, endpoint=False)])
    p = v[tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    near = np.flatnonzero((p[:, :, 0].min(1) > 0) & (np.abs(n[:, 0]) > .2 * np.linalg.norm(n, axis=1)))
    hit = inside_loop(p[near].reshape(-1, 3)[:, 1:], wide).reshape(-1, 3).any(1)
    for i, t in enumerate(near):
        if not hit[i]:
            hit[i] = inside_loop(dense, p[t][:, 1:]).any()
    gone = np.zeros(len(tri), bool)
    gone[near[hit]] = True
    directed = {(a, b) for f in tri[gone] for a, b in zip(f, np.roll(f, -1))}
    after = {a: b for a, b in directed if (b, a) not in directed}
    walk = [min(after)]
    while after[walk[-1]] != walk[0]:
        walk.append(after[walk[-1]])
        if len(walk) > len(after):
            raise ValueError('the hole has more than one edge')
    if len(walk) != len(after):
        raise ValueError('the hole has more than one edge')
    return tri[~gone], np.array(walk)


def sew(v, hole, root):
    """Triangles between the edge of the hole and the root ring (both index loops, same direction). Of all ways to close the
    gap it takes the one with the shortest edges among those that do not fold over, seen from the side."""
    near = np.linalg.norm(v[hole][:, None] - v[root][None], axis=2)
    i, j = np.unravel_index(near.argmin(), near.shape)  # nothing can cross the shortest edge
    hole, root = (np.r_[np.roll(k, -s), k[s]] for k, s in ((hole, i), (root, j)))
    near = np.linalg.norm(v[hole][:, None] - v[root][None], axis=2)
    p, q, way = v[hole][:, 1:], v[root][:, 1:], turned(v[root][:, 1:])
    n, m = len(hole), len(root)

    def bad(a, b, c):
        return 1e6 * (way * ((b - a)[..., 0] * (c - a)[..., 1] - (b - a)[..., 1] * (c - a)[..., 0]) <= 0)
    along_hole = bad(p[:-1, None], p[1:, None], q[None])  # [step of the hole, corner on the root]
    along_root = bad(p[:, None], q[None, 1:], q[None, :-1])
    cost, step = np.full((n, m), np.inf), np.zeros((n, m), bool)
    cost[0, 0] = 0
    for i in range(n):
        for j in range(m):
            a = cost[i - 1, j] + along_hole[i - 1, j] if i else np.inf
            b = cost[i, j - 1] + along_root[i, j - 1] if j else np.inf
            if i or j:
                step[i, j], cost[i, j] = a <= b, min(a, b) + near[i, j]
    out, i, j = [], n - 1, m - 1
    while i or j:
        if step[i, j]:
            out.append((hole[i - 1], hole[i], root[j]))
            i -= 1
        else:
            out.append((hole[i], root[j], root[j - 1]))
            j -= 1
    return np.array(out)


def turned(loop):
    """Direction in which a closed loop runs, +1 or -1."""
    y, z = loop.T
    return np.sign((y * np.roll(z, -1) - z * np.roll(y, -1)).sum())


def add_ears(v, tri, rings_for):
    """Head with both ears as one surface. rings_for(v, tri) -> rings at x > 0; the other ear is its mirror image.
    Returns points, triangles, and per point -1 for the head or its ring number (+100 on the mirrored side)."""
    part = np.full(len(v), -1)
    for side in (1, -1):
        w, t = v * [side, 1, 1], tri if side == 1 else tri[:, ::-1]
        rings = rings_for(w, t)
        t, hole = cut(w, t, rings[0][:, 1:])
        points, faces = strip(rings, len(w))
        root = len(w) + np.arange(rings.shape[1])
        w = np.concatenate([w, points])
        if turned(w[hole][:, 1:]) != turned(w[root][:, 1:]):
            root = root[[0, *range(len(root) - 1, 0, -1)]]
        seam = sew(w, hole, root)
        # every edge must be used once in each direction: `hole` runs the way the removed triangles ran
        have = {(a, b) for f in seam for a, b in zip(f, np.roll(f, -1))}
        if (faces[0][0], faces[0][1]) in have:
            faces = faces[:, ::-1]
        t = np.concatenate([t, seam, faces])
        part = np.r_[part, (np.minimum(np.arange(len(points)) // rings.shape[1], len(rings)) + (100 if side < 0 else 0))]
        v, tri = w * [side, 1, 1], t if side == 1 else t[:, ::-1]
    used = np.unique(tri)
    new = np.full(len(v), -1)
    new[used] = np.arange(len(used))
    return v[used], new[tri], part[used]
