"""Cut eye and mouth openings into a head that is a grid of rings, at outlines drawn in its front picture.

Around every opening the grid is replaced by loops that follow the drawn outline, so the edge is smooth and can be edited
without dragging its surroundings. All new points lie on the surface of the grid, so the shape does not change. The eyes are
separate pieces that sit a little behind the lid edge, the mouth is a closed pocket. See researches/Q2/e16 for measurements.

Coordinates as in outline_surface.py: x sideways, y down from the crown, z towards the front.
"""
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline, splev, splprep
from scipy.ndimage import binary_erosion, distance_transform_edt


def _trace(points, minimum, label, closed=False):
    """Validate a user trace before normalizing its arc length."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < minimum or not np.isfinite(p).all():
        raise ValueError(f'{label}: expected at least {minimum} finite 2D points')
    if closed and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    if len(p) < minimum or len(np.unique(p, axis=0)) < minimum:
        raise ValueError(f'{label}: degenerate trace')
    if np.any(np.linalg.norm(np.diff(p, axis=0), axis=1) <= 1e-12):
        raise ValueError(f'{label}: repeated consecutive points')
    return p


def closed_curve(points, n, loose=0.):
    """n points at even distance on a smooth closed curve; `loose` is the mean squared distance it may keep from the points."""
    points = _trace(points, 3, 'closed outline', closed=True)
    q = np.vstack([points, points[:1]])
    knots, _ = splprep(q.T, s=loose * len(q), per=1)
    fine = np.array(splev(np.linspace(0, 1, 2001), knots)).T
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    if not np.isfinite(way).all() or way[-1] <= 1e-12:
        raise ValueError('closed outline: degenerate fitted curve')
    return np.stack([np.interp(np.arange(n) / n * way[-1], way, fine[:, k]) for k in range(fine.shape[1])], 1)


def lens(line, half, n):
    """Narrow closed outline around a drawn mouth line, pointed at both corners."""
    line = _trace(line, 2, 'mouth line')
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    knots, _ = splprep(np.asarray(line, float).T, u=way / way[-1], s=0, k=min(3, len(line) - 1))
    t = (1 - np.cos(np.linspace(0, np.pi, n // 2 + 1))) / 2
    mid = np.array(splev(t, knots)).T
    along = np.array(splev(t, knots, der=1)).T
    speed = np.linalg.norm(along, axis=1)
    if not np.isfinite(speed).all() or np.any(speed <= 1e-12):
        raise ValueError('mouth line: degenerate fitted tangent')
    out = np.stack([along[:, 1], -along[:, 0]], 1) / speed[:, None]
    wide = (half * np.sqrt(np.clip(4 * t * (1 - t), 0, 1)))[:, None]
    return np.vstack([mid + out * wide, (mid - out * wide)[-2:0:-1]])


def on_ink(rgb, line, reach, n=9):
    """Move a roughly traced mouth line onto the drawn one: the middle of the dark ink within `reach` above and below. Where the
    line is drawn with a gap, its neighbours decide. Where ink is found next to less than 60% of the line, the traced shape is kept
    and moved as a whole; where nothing dark is near, it stays."""
    line = _trace(line, 2, 'mouth line')
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.shape[0] or not rgb.shape[1]:
        raise ValueError('mouth ink search: empty or invalid RGB picture')
    if not np.isfinite(reach) or reach < 0 or n < 2:
        raise ValueError('mouth ink search: invalid reach or sample count')
    grey = rgb.astype(float).mean(2)
    if (np.any(line < 0) or np.any(line[:, 0] > grey.shape[1] - 1)
            or np.any(line[:, 1] > grey.shape[0] - 1)):
        raise ValueError('mouth line: trace outside the picture')
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    way /= way[-1]
    t = np.linspace(0, 1, 6 * n)
    q = np.stack([np.interp(t, way, line[:, k]) for k in (0, 1)], 1)
    rows, few = np.arange(-int(reach), int(reach) + 1), np.linspace(0, 6 * n - 1, n).astype(int)
    for _ in range(3):
        yy = q[:, 1:].astype(int) + rows
        valid = (yy >= 0) & (yy < grey.shape[0])
        # Clip only for array access; out-of-picture samples contribute no ink
        # and cannot wrap into the opposite edge or bias the skin statistics.
        strip = grey[np.clip(yy, 0, grey.shape[0] - 1), q[:, :1].astype(int)]
        skin, minimum = np.median(strip[valid]), strip[valid].min()
        dark = np.where(valid, np.clip(skin - max(25 if skin - minimum > 50 else .5 * (skin - minimum), 4) - strip, 0, None), 0)
        weight = dark.sum(1)
        if weight.max() == 0:
            return q[few]
        shift = (dark * rows).sum(1) / np.maximum(weight, 1e-9)
        ok = weight > .3 * weight.max()
        if np.ptp(t[ok]) > .6 and ok.sum() > 12:
            bend = np.polynomial.Polynomial.fit(t[ok], q[ok, 1] + shift[ok], 3)(t)
            if np.isfinite(bend).all() and bend.min() >= 0 and bend.max() <= grey.shape[0] - 1:
                return np.stack([q[:, 0], bend], 1)[few]
        move = (weight * shift).sum() / weight.sum()
        q[:, 1] += np.clip(move, -q[:, 1].min(), grey.shape[0] - 1 - q[:, 1].max())
    return q[few]


def grown(loop, by):
    """The closed loop moved outwards by `by`. The directions are smoothed first, so that they fan out around a sharp corner."""
    along = np.roll(loop, -1, 0) - np.roll(loop, 1, 0)
    out = np.stack([along[:, 1], -along[:, 0]], 1) / (np.linalg.norm(along, axis=1)[:, None] + 1e-12)
    area = (loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]).sum()
    for _ in range(3):
        out = (np.roll(out, 1, 0) + 2 * out + np.roll(out, -1, 0)) / 4
    return loop + out / (np.linalg.norm(out, axis=1)[:, None] + 1e-12) * by * np.sign(area)


class Sheet:
    """Smooth surface through a grid [levels, turns, 3]; the place on it is (row, column), column 0 in front."""

    def __init__(self, grid):
        self.grid, (self.levels, self.turns) = grid, grid.shape[:2]
        m = self.margin = 6
        columns = np.arange(-m, self.turns + m)
        self.part = [RectBivariateSpline(np.arange(self.levels), columns, grid[:, columns % self.turns, k]) for k in range(3)]
        a, b = np.meshgrid(np.linspace(self.levels * .2, self.levels * .8, 240), np.linspace(-self.turns * .24, self.turns * .24, 360), indexing='ij')
        place = np.stack([a.ravel(), b.ravel()], 1)
        self.find = LinearNDInterpolator(self.at(place)[:, :2], place)  # x, y in the front picture -> place on the face

    def at(self, place):
        a, b = place[:, 0], (place[:, 1] + self.margin) % self.turns - self.margin
        return np.stack([f.ev(a, b) for f in self.part], 1)

    def normal(self, place):
        a, b = place[:, 0], (place[:, 1] + self.margin) % self.turns - self.margin
        da, db = (np.stack([f.ev(a, b, dx=i, dy=1 - i) for f in self.part], 1) for i in (1, 0))
        n = np.cross(da, db)
        return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)


def within(loop, points):
    """Which points lie inside a closed line?"""
    a, b, inside = loop, np.roll(loop, -1, 0), np.zeros(len(points), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            inside ^= ((points[:, 1] < y0) != (points[:, 1] < y1)) & (points[:, 0] < x0 + (points[:, 1] - y0) * (x1 - x0) / (y1 - y0))
    return inside


def zipper(a, b, xy):
    """Triangles between two loops of vertex numbers that run the same way around: the shortest set of cross edges without a
    flipped or needle-thin triangle, if there is one."""
    j0 = int(np.argmin(np.linalg.norm(xy[b] - xy[a[0]], axis=1)))
    b = np.roll(b, -j0)
    A, B, n, m = xy[np.r_[a, a[0]]], xy[np.r_[b, b[0]]], len(a), len(b)
    way = np.sign((A[:-1, 0] * A[1:, 1] - A[1:, 0] * A[:-1, 1]).sum())

    def price(p, q, r):
        sides = [np.linalg.norm(q - p), np.linalg.norm(r - q), np.linalg.norm(p - r)]
        size = way * ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
        return sum(sides) + max(0, .15 - size / max(sides) ** 2) * 1e3
    cost, back = np.full((n + 1, m + 1), np.inf), np.zeros((n + 1, m + 1), int)
    cost[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i and cost[i - 1, j] + (c := price(A[i - 1], B[j], A[i])) < cost[i, j]:
                cost[i, j], back[i, j] = cost[i - 1, j] + c, 0
            if j and cost[i, j - 1] + (c := price(A[i], B[j - 1], B[j])) < cost[i, j]:
                cost[i, j], back[i, j] = cost[i, j - 1] + c, 1
    out, i, j = [], n, m
    while i or j:
        if back[i, j] == 0:
            out.append((a[i - 1], b[j % m], a[i % n]))
            i -= 1
        else:
            out.append((a[i % n], b[j - 1], b[j % m]))
            j -= 1
    return out


def band(a, b):
    """Triangles between two loops with the same number of points."""
    return [t for i in range(len(a)) for k in [(i + 1) % len(a)] for t in ((a[i], b[i], b[k]), (a[i], b[k], a[k]))]


def border(cells):
    """Corners around a connected set of grid cells, in order. cells[row, column] is True where a cell is taken out."""
    step = {}
    rows, columns = np.nonzero(cells)

    def taken(r, c):
        return 0 <= r < cells.shape[0] and 0 <= c < cells.shape[1] and cells[r, c]
    for r, c in zip(rows, columns):
        for other, p, q in (((r - 1, c), (r, c), (r, c + 1)), ((r, c + 1), (r, c + 1), (r + 1, c + 1)), ((r + 1, c), (r + 1, c + 1), (r + 1, c)), ((r, c - 1), (r + 1, c), (r, c))):
            if not taken(*other):
                if p in step:
                    raise ValueError('the opening touches itself on this grid')
                step[p] = q
    if not step:
        raise ValueError('the opening covers no grid cells')
    first = p = next(iter(step))
    loop = [p]
    while step[p] != first:
        p = step[p]
        loop.append(p)
    if len(loop) != len(step):
        raise ValueError('the opening leaves an island on this grid')
    return loop


def cut(sheet, outlines, loops=(.009, .02), height=1.):
    """Head mesh with openings.

    outlines: {name: closed curve [n, 2] in x, y of the front picture}. loops: distances of the extra edge loops, in shares of
    `height`; an empty tuple joins the outline directly to the grid. Returns points' places on the sheet, triangles, and per
    opening the vertex numbers of its loops, the opening itself first."""
    levels, turns = sheet.levels, sheet.turns
    shift = turns // 2  # work with the face in the middle
    gone = np.zeros((levels - 1, turns), bool)
    place = [np.stack(np.meshgrid(np.arange(levels), np.arange(turns), indexing='ij'), -1).reshape(-1, 2).astype(float)]
    count, faces, rings = levels * turns, [], {}
    sub = (np.arange(7) + .5) / 7
    for name, line in outlines.items():
        line = np.asarray(line, float)
        if line.ndim != 2 or line.shape[1] != 2 or len(line) < 3 or not np.isfinite(line).all():
            raise ValueError(f'{name}: trace a finite closed outline with at least three points')
        with np.errstate(over='ignore', invalid='ignore'):
            q = line - line[0]
            area = (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum()
        if not np.isfinite(area) or area == 0 or np.any(np.all(line == np.roll(line, 1, 0), axis=1)):
            raise ValueError(f'{name}: the drawn outline is degenerate; trace an ordered nonzero-area loop')
        curves = [line] + [grown(line, d * height) for d in loops]
        if not all(np.isfinite(c).all() for c in curves):
            raise ValueError(f'{name}: the grown outline is non-finite; check the loop widths')
        spots = [sheet.find(c) for c in curves]
        if not all(s.shape == line.shape and np.isfinite(s).all() for s in spots):
            raise ValueError(f'{name}: the outline or its extra loops lie outside the front surface; check the trace')
        if any((s[:, 0] < 0).any() or (s[:, 0] > levels - 1).any() or (s[:, 1] < -shift).any() or (s[:, 1] >= turns - shift).any() for s in spots):
            raise ValueError(f'{name}: the inverse outline lies outside the editable grid')
        reach = grown(spots[-1], .3)  # keep some room for the triangles between loop and grid
        a0, b0 = np.floor(spots[-1].min(0)).astype(int) - 1
        a1, b1 = np.ceil(spots[-1].max(0)).astype(int) + 1
        if a0 < 0 or a1 >= levels - 1 or b0 + shift < 0 or b1 + shift >= turns:
            raise ValueError(f'{name}: the outline leaves no grid margin for its extra loops')
        cells = np.zeros((levels - 1, turns), bool)
        for a in range(a0, a1 + 1):
            for b in range(b0, b1 + 1):
                inside = np.stack(np.meshgrid(a + sub, b + sub, indexing='ij'), -1).reshape(-1, 2)
                cells[a, b + shift] = within(reach, inside).any()
        if not cells.any():
            raise ValueError(f'{name}: the outline covers no grid cells; use a clearer trace or a finer grid')
        if (cells & gone).any():
            raise ValueError(f'{name} is too close to another opening for this grid')
        gone |= cells
        edge = [(r, c - shift) for r, c in border(cells)]
        ids = []
        for s in spots:
            ids.append(np.arange(count, count + len(s)))
            place.append(s)
            count += len(s)
        outer = np.array([r * turns + c % turns for r, c in edge])
        flat = {}
        for k, p in zip(outer, edge):
            flat[k] = p
        for i, s in zip(ids, spots):
            flat.update(zip(i, map(tuple, s)))
        xy = np.zeros((count, 2))
        for k, p in flat.items():
            xy[k] = p

        def turning(loop):
            q = xy[loop]
            return np.sign((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum())
        if turning(outer) != turning(ids[-1]):
            outer = outer[::-1]
        new = [t for x, y in zip(ids, ids[1:]) for t in band(x, y)] + zipper(ids[-1], outer, xy)
        if turning(ids[0]) < 0:
            new = [t[::-1] for t in new]
        faces += new
        rings[name] = ids
    k = np.arange(levels * turns).reshape(levels, turns)
    a, b, c, d = k[:-1], k[1:], np.roll(k, -1, 1)[1:], np.roll(k, -1, 1)[:-1]
    keep = ~np.roll(gone, -shift, 1)
    grid = np.concatenate([np.stack([a, b, c], -1)[keep], np.stack([a, c, d], -1)[keep]])
    return np.vstack(place), grid, np.array(faces), rings


def _vertex_normals(P, F):
    a = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = np.zeros_like(P)
    for k in range(3):
        np.add.at(n, F[:, k], a)
    return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)


def _shrinking(line, steps):
    """The closed line and smaller copies of it towards its middle, the last one a point: positions and triangles."""
    n, mid = len(line), line.mean(0)
    P = np.vstack([mid + (line - mid) * (1 - k / steps) for k in range(steps)] + [mid[None]])
    F = [t for k in range(steps - 1) for t in band(np.arange(n) + k * n, np.arange(n) + (k + 1) * n)]
    last = (steps - 1) * n
    return P, np.array(F + [(last + (k + 1) % n, last + k, steps * n) for k in range(n)])


def eye_picture(rgb, line, room, edge):
    """Cut-out of the front picture around an eye. What lies outside the drawn line is filled from inside, so that nothing of the
    skin or the lashes shows when the eye is seen past the lid. Returns the picture and its corner (x, y) and size."""
    x0, y0 = np.floor(line.min(0) - room).astype(int)
    x1, y1 = np.ceil(line.max(0) + room).astype(int)
    crop = rgb[y0:y1, x0:x1]
    y, x = np.mgrid[y0:y1, x0:x1]
    inside = within(line, np.stack([x.ravel() + .5, y.ravel() + .5], 1)).reshape(x.shape)
    inside = binary_erosion(inside, iterations=max(1, int(edge)))
    near = distance_transform_edt(~inside, return_indices=True)[1]
    return crop[near[0], near[1]], np.array([x0, y0]), np.array([x1 - x0, y1 - y0])


def open_head(grid, height, eyes, mouth, front, slide, place_on=None, rim=.0155, behind=.017, room=.02, deep=.045, loops=(.009, .02)):
    """Head with cut eyes and mouth, two eye pieces and a mouth pocket.

    grid: [levels, turns, 3]. eyes: {name: closed outline}, mouth: drawn line, all in x, y of the grid. front: front picture;
    slide moves it so that the turning axis is at 0. Sizes in shares of `height`: thickness of the lid edge, how far the eye sits
    behind the skin, how far it reaches under the lids, depth of the mouth. Returns {name: dict(points, faces, uv, picture)};
    picture None: use the painted picture of the head; place_on(row, share of a turn) says where a point lies in it. Also returns
    the loops around each opening, the opening itself first."""
    sheet = Sheet(grid)
    lines = {**eyes, 'mouth': lens(mouth, .0035 * height, 24)}
    place, old, new, rings = cut(sheet, lines, loops, height)
    P = sheet.at(place)
    P[:grid.shape[0] * grid.shape[1]] = grid.reshape(-1, 3)
    P[:grid.shape[1]] = grid[0].mean(0)
    F = np.vstack([old, new])
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 0] >= 0)]
    # which way does the skin face? the normal must point out of the head
    n = _vertex_normals(P, F)
    if (n * (P - P.mean(0))).sum() < 0:
        F, n = F[:, ::-1], -n
    parts, count = {}, len(P)
    points, uv, faces = [P], [place], [F]
    for name, line in lines.items():
        ring = rings[name][0]
        inward = -n[ring]
        middle = inward.mean(0) / np.linalg.norm(inward.mean(0))
        for _ in range(4):
            inward = (np.roll(inward, 1, 0) + 2 * inward + np.roll(inward, -1, 0)) / 4
        inward += middle  # half towards the back of the head, half square to the skin
        inward /= np.linalg.norm(inward, axis=1)[:, None]
        steps = [0, .4 * rim, rim] if name != 'mouth' else [0, .4 * rim]
        # the edge gets the colour from a little outside: on the drawn line itself white, lash and skin alternate
        colour = (place[ring] + place[rings[name][min(1, len(rings[name]) - 1)]]) / 2
        last = None
        for d in steps:
            ids = np.arange(count, count + len(ring))
            points.append(P[ring] + inward * d * height)
            uv.append(colour)
            if last is not None:
                faces.append(np.array(band(last, ids)))
            last, count = ids, count + len(ring)
        # the wall must carry on from the skin: along a shared edge both triangles run in opposite directions
        walls = np.vstack(faces[1 - len(steps):])
        first = count - len(steps) * len(ring)
        skin = any((np.roll(F, -k, 1)[:, :2] == ring[:2]).all(1).any() for k in range(3))
        wall = any((np.roll(walls, -k, 1)[:, :2] == (first, first + 1)).all(1).any() for k in range(3))
        if skin == wall:
            for k in range(len(steps) - 1):
                faces[-1 - k] = faces[-1 - k][:, ::-1]
        if name == 'mouth':
            wide = np.vstack([grown(line, .004 * height), grown(line, .010 * height)])
            q = np.vstack(points)[last]
            axis = middle
            loop = [q]
            for w, d in zip(np.split(wide, 2), (.35, 1.)):
                loop.append(np.concatenate([w, q[:, 2:]], 1) + axis * (d * deep - .4 * rim) * height)
            flat, tri = _shrinking(loop[-1], 2)
            m = len(line)
            tri = np.vstack([np.array(band(np.arange(m), np.arange(m) + m) + band(np.arange(m) + m, np.arange(m) + 2 * m)), tri + 2 * m])
            points_in = np.vstack(loop[:2] + [flat])
            parts['mouth'] = dict(points=points_in, faces=tri, uv=np.zeros((len(points_in), 2)), picture=np.full((8, 8, 3), (112, 44, 44), np.uint8))
        else:
            wide = grown(line, room * height)
            flat, tri = _shrinking(wide, 6)
            z = sheet.at(sheet.find(flat))[:, 2]
            points_in = np.concatenate([flat, z[:, None]], 1) + middle * behind * height
            picture, corner, size = eye_picture(front, line - [slide, 0], (room + .01) * height, .003 * height)
            parts[name] = dict(points=points_in, faces=tri, uv=(flat - [slide, 0] - corner) / size, picture=picture)
    for q in parts.values():  # eyes face the viewer, and so does the inside of the mouth
        a = q['points'][q['faces']]
        if np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])[:, 2].sum() < 0:
            q['faces'] = q['faces'][:, ::-1]
    place = np.vstack(uv)
    head = dict(points=np.vstack(points), faces=np.vstack(faces), uv=np.stack([place[:, 1] / sheet.turns, place[:, 0]], 1), picture=None)
    head = close_foot(unwrap_seam(head), sheet)
    turn, row = head['uv'].T
    head['uv'] = np.stack([turn, row / (sheet.levels - 1)], 1) if place_on is None else place_on(row, turn)
    return {'head': head, **parts}, rings


def unwrap_seam(part):
    """Give the triangles behind the seam their own copies, so that the picture does not run backwards there."""
    uv, F = part['uv'] % [1, 1e9], part['faces'].copy()
    crossing = np.ptp(uv[F][:, :, 0], axis=1) > .5
    low = np.unique(F[crossing][uv[F[crossing]][:, :, 0] < .5])
    copy = np.arange(len(uv))
    copy[low] = len(uv) + np.arange(len(low))
    F[crossing] = np.where(uv[F[crossing]][:, :, 0] < .5, copy[F[crossing]], F[crossing])
    return {**part, 'points': np.vstack([part['points'], part['points'][low]]), 'uv': np.vstack([uv, uv[low] + [1, 0]]), 'faces': F}


def close_foot(part, sheet):
    """Flat lid on the cut through the neck."""
    P, uv, F = part['points'], part['uv'], part['faces']
    count, m = len(P), sheet.turns
    ring = np.arange((sheet.levels - 1) * m, sheet.levels * m)
    lid = np.vstack([P[ring], P[ring].mean(0)])
    tri = np.array([(count + k, count + (k + 1) % m, count + m) for k in range(m)])
    if np.cross(lid[1] - lid[0], lid[-1] - lid[0])[1] < 0:
        tri = tri[:, ::-1]
    return {**part, 'points': np.vstack([P, lid]), 'uv': np.vstack([uv, uv[ring], uv[ring[:1]]]), 'faces': np.vstack([F, tri])}


def write_glb(path, parts, height, centre_z, skin):
    """One named node per part. y up, 1 unit = height, face towards +z. skin: picture of the head."""
    data, views, access, meshes, nodes, images, materials = b'', [], [], [], [], [], []

    def add(x):
        nonlocal data
        x += b' ' * (-len(x) % 4)
        views.append({'buffer': 0, 'byteOffset': len(data), 'byteLength': len(x)})
        data += x
        return len(views) - 1

    def number(x, kind, code, **more):
        access.append({'bufferView': add(x.tobytes()), 'componentType': code, 'count': x.size if kind == 'SCALAR' else len(x), 'type': kind, **more})
        return len(access) - 1
    flip = np.array([1, -1, 1])
    for name, q in parts.items():
        P = ((q['points'] - [0, 0, centre_z]) * flip / height).astype('<f4')
        F = q['faces'][:, ::-1]  # mirroring y turns the triangles over
        a = P[F]
        F = F[np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) > 1e-12]
        _, weld = np.unique(P.round(6), axis=0, return_inverse=True)
        first = np.zeros(weld.max() + 1, int)
        first[weld.ravel()] = np.arange(len(P))
        n = _vertex_normals(P[first].astype(float), weld.ravel()[F])[weld.ravel()]
        picture = Image.fromarray(q['picture']) if q['picture'] is not None else skin
        b = io.BytesIO()
        picture.save(b, 'JPEG', quality=92)
        images.append({'bufferView': add(b.getvalue()), 'mimeType': 'image/jpeg'})
        materials.append({'name': name, 'doubleSided': name == 'head', 'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': 1, 'baseColorTexture': {'index': len(images) - 1}}})
        where = {'POSITION': number(P, 'VEC3', 5126, min=P.min(0).tolist(), max=P.max(0).tolist()), 'NORMAL': number(n.astype('<f4'), 'VEC3', 5126),
                 'TEXCOORD_0': number(q['uv'].astype('<f4'), 'VEC2', 5126)}
        meshes.append({'name': name, 'primitives': [{'attributes': where, 'indices': number(F.astype('<u4').ravel(), 'SCALAR', 5125), 'material': len(materials) - 1}]})
        nodes.append({'name': name, 'mesh': len(meshes) - 1})
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': nodes, 'meshes': meshes, 'materials': materials, 'images': images,
           'textures': [{'source': k, 'sampler': 0} for k in range(len(images))], 'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 33071}],
           'buffers': [{'byteLength': len(data)}], 'bufferViews': views, 'accessors': access}
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(data), b'BIN\0') + data
    Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks)
