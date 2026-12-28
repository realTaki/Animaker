"""Turn angle of every frame of a turntable film, from marks drawn on the head and not from its outline.

Small marks (eyes, brows, ears) are followed through the film. On a head that turns about an upright axis in front of a fixed
camera, a mark at (x, z) from the axis is seen in column axis + x cos(yaw) - z sin(yaw). All marks together give the angles,
the column of the axis and the marks in space. Yaw 0 is the front, at 90 the face points left in the picture.

Bare stretches (the back of a bald head) carry no marks: use `trusted` and leave those frames out.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize
from scipy.spatial import cKDTree


def follow(pictures, inside, cuts=(), closed=True, every=6, window=21):
    """Follow marks forwards and backwards from every sixth frame. pictures: rgb arrays, inside: where marks may lie (keep away
    from the outline, whose points are not fixed on the head). cuts: frames where the film jumps. closed: the last frame shows
    the same side as the first. Returns one {frame: (column, row)} per mark."""
    n = len(pictures)
    if n == 0 or len(inside) != n:
        raise ValueError("follow requires a nonempty picture roster and one inside mask per picture")
    gray = [cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in pictures]
    options = {'winSize': (window, window), 'maxLevel': 2, 'criteria': (3, 30, .01)}
    height, width = gray[0].shape
    marks = []
    for s in range(0, n, every):
        first = cv2.goodFeaturesToTrack(gray[s], 60, .04, 9, mask=inside[s].astype(np.uint8), blockSize=9)
        if first is None:
            continue
        found = [{s: tuple(p[0])} for p in first]
        for way in (1, -1):
            live, at, i = np.arange(len(first)), first.copy(), s
            for _ in range(n - 1):
                j = i + way
                if not len(live) or max(i, j) in cuts or not (closed or 0 <= j < n):
                    break
                j %= n
                if closed and {i, j} == {0, n - 1} and 0 in cuts:
                    break
                there, ok, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], at, None, **options)
                back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], there, None, **options)
                spot = np.round(there[:, 0]).astype(int)
                keep = (spot >= 0).all(1) & (spot[:, 0] < width) & (spot[:, 1] < height)
                keep[keep] = inside[j][spot[keep, 1], spot[keep, 0]]
                keep &= (ok[:, 0] == 1) & (ok2[:, 0] == 1) & (np.abs(back - at).max((1, 2)) < .4) & (np.linalg.norm((there - at)[:, 0], axis=1) < 25)
                live, at, i = live[keep], there[keep], j
                for k, p in zip(live, at):
                    found[k].setdefault(i, tuple(p[0]))
        marks += [m for m in found if len(m) >= 8]
    return marks


class Turntable:
    """Angles (`yaw`), axis column (`axis`) and place of the marks, solved from `follow` and a rough first guess of the angles.

    The guess needs the right direction and roughly the right total, not the right speed. Each piece between cuts has its own
    smooth angle curve with a knot about every nine frames."""

    def __init__(self, marks, guess, axis, cuts=(), size=500, gap=9, rounds=4):
        guess = np.asarray(guess, float)
        if guess.ndim != 1 or len(guess) < 2 or not np.isfinite(guess).all():
            raise ValueError("guess must contain at least two finite frame angles")
        if not np.isfinite([axis, size, gap]).all() or size <= 0 or gap <= 0:
            raise ValueError("axis, size and knot gap must be finite, with positive size and gap")
        cuts = tuple(cuts)
        if (any(isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer))
                for c in cuts) or any(b - a < 2 for a, b in zip((0, *cuts), (*cuts, len(guess))))):
            raise ValueError("cuts must be ordered frame indices giving at least two frames per piece")
        marks = list(marks)
        if not marks:
            raise ValueError("no mark tracks: absolute turn angle cannot be estimated")
        for i, mark in enumerate(marks):
            if not mark:
                raise ValueError(f"mark track {i} is empty")
            if any(isinstance(f, (bool, np.bool_)) or not isinstance(f, (int, np.integer))
                   or not 0 <= f < len(guess) for f in mark):
                raise ValueError(f"mark track {i} has an invalid frame index")
            xy = np.asarray(list(mark.values()), float)
            if xy.shape != (len(mark), 2) or not np.isfinite(xy).all():
                raise ValueError(f"mark track {i} requires finite (column, row) observations")
        self.n, self.size, self.count = len(guess), size, len(marks)
        self.mark = np.repeat(np.arange(len(marks)), [len(m) for m in marks])
        self.frame = np.concatenate([list(m) for m in marks]).astype(int)
        spots = np.concatenate([np.array(list(m.values()), float) for m in marks])
        self.column, self.row = spots.T
        # many marks on one spot count once
        self.crowd = np.zeros(len(spots))
        for f in range(self.n):
            k = np.flatnonzero(self.frame == f)
            if len(k):
                self.crowd[k] = 1 / np.array([len(q) for q in cKDTree(spots[k]).query_ball_point(spots[k], size * .025)])
        ends = [0, *cuts, self.n]
        self.pieces = [(a, b, np.linspace(a, b - 1, max(3, round((b - a) / gap) + 1))) for a, b in zip(ends, ends[1:])]
        x = np.r_[np.concatenate([np.asarray(guess, float)[np.round(k).astype(int)] for _, _, k in self.pieces]), axis / 10]
        start, weight = x[0], self.crowd

        def residual(x):
            off, front, X, Z = self._marks(x, weight)
            bend = [np.diff(q, 2) for q in self._split(x)]
            return np.r_[np.sqrt(weight) * off, np.sqrt(weight) * np.minimum(front, 0) * .1, np.concatenate(bend) * .3, np.hypot(X, Z) / size * .75, x[0] - start]
        for _ in range(rounds):
            x = least_squares(residual, x, max_nfev=15, x_scale=np.r_[np.full(len(x) - 1, 5.), 1.]).x
            off = self._marks(x, weight)[0]
            weight = self.crowd / (1 + (off / max(1, 2 * np.median(np.abs(off)))) ** 2)
        self.x, self.weight, self.axis = x, weight, x[-1] * 10
        self.off, _, self.X, self.Z = self._marks(x, weight)
        self.yaw = self._yaw(x)
        self._face_front()

    def _split(self, x):
        return np.split(x[:-1], np.cumsum([len(k) for _, _, k in self.pieces])[:-1])

    def _yaw(self, x):
        return np.concatenate([CubicSpline(k, q, bc_type='natural')(np.arange(a, b)) for (a, b, k), q in zip(self.pieces, self._split(x))])

    def _marks(self, x, w):
        """Best place of every mark for these angles; how far each sighting is off, and its depth in front of the axis."""
        t = np.radians(self._yaw(x))[self.frame]
        c, s, u = np.cos(t), -np.sin(t), self.column - x[-1] * 10

        def total(v):
            return np.bincount(self.mark, w * v, self.count)
        cc, cs, ss, cu, su = total(c * c) + 1e-3, total(c * s), total(s * s) + 1e-3, total(c * u), total(s * u)
        det = cc * ss - cs * cs
        X, Z = (ss * cu - cs * su) / det, (cc * su - cs * cu) / det
        return X[self.mark] * c + Z[self.mark] * s - u, Z[self.mark] * c - X[self.mark] * s, X, Z

    def _face_front(self):
        """Yaw 0 is where the marks are mirror images of each other. `middle` is the column offset of the mirror plane."""
        t = np.radians(self.yaw)[self.frame]
        low, high = np.full(self.count, np.inf), np.full(self.count, -np.inf)
        np.minimum.at(low, self.mark, t)
        np.maximum.at(high, self.mark, t)
        w = np.bincount(self.mark, self.weight, self.count)
        good = (high - low > np.radians(25)) & (np.bincount(self.mark) > 20) & (np.bincount(self.mark, self.weight * np.abs(self.off), self.count) < 1.5 * w)
        Y = np.bincount(self.mark, self.weight * self.row, self.count) / w
        P, q = np.c_[self.X, Y, self.Z][good], self.size / 500
        # The fitted relative trajectory remains a proposal when the long-span
        # observations cannot establish a frontal symmetry reference. In this
        # case the offset is provisional zero, not a measured mirror plane.
        self.front_supported, self.middle = False, 0.
        if len(P) < 2 or not np.isfinite(P).all() or len(np.unique(P, axis=0)) < 2:
            return

        def unlike(p, limit):
            c, s = np.cos(np.radians(p[0])), np.sin(np.radians(p[0]))
            x, z = P[:, 0] * c + P[:, 2] * s, P[:, 2] * c - P[:, 0] * s
            return np.minimum(cKDTree(np.c_[x, P[:, 1], z]).query(np.c_[2 * p[1] - x, P[:, 1], z])[0], limit * q).mean()
        first = min(((unlike((a, m * q), 15), a, m * q) for a in np.arange(-30, 31, 1.) for m in np.arange(-12, 13, 2.)))[1:]
        turn, middle = minimize(unlike, first, (8,), method='Nelder-Mead', options={'initial_simplex': np.array(first) + [[0, 0], [2, 0], [0, 2 * q]]}).x
        if not np.isfinite([turn, middle]).all():
            return
        self.front_supported, self.middle = True, middle
        self.yaw = self.yaw + turn

    def trusted(self, least=8):
        """Mark-count support conditional on a long-span frontal reference.

        If that reference is absent, all angles are provisional, not trusted.
        Mark support is not independently measured camera accuracy.
        """
        if not self.front_supported:
            return np.zeros(self.n, dtype=bool)
        return np.bincount(self.frame, self.weight, self.n) >= least
