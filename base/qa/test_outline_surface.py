import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from outline_surface import HeadSurface, axes, feature_smoothing, fit, outline_samples  # noqa: E402

H = 200
HALF = np.array([70., 100., 85.])  # an ellipsoid head, crown at y = 0


def ellipsoid(yaw, pitch, noise=None):
    """Exact mask of the ellipsoid; `noise` moves both side edges of every row."""
    right, down, _ = axes(yaw, pitch)
    c = np.array([0, HALF[1], 0])
    M = np.array([right * HALF, down * HALF])
    Q = np.linalg.inv(M @ M.T)
    y, x = np.mgrid[:300, :300] + .5
    d = np.stack([x - 150 - right @ c, y - 50 - down @ c], -1)
    m = np.einsum('...i,ij,...j', d, Q, d) < 1
    if noise is not None:
        m = np.stack([np.roll(row, int(k)) for row, k in zip(m, noise)])
    m[50 + H:] = False
    return m


def true_radius(s):
    d = s.half / HALF
    return np.minimum(1 / np.sqrt((d ** 2).sum(-1)), s.floor(s.half))


class OutlineSurfaceTest(unittest.TestCase):
    def solve(self, views, noise=None, **keys):
        s = HeadSurface(H, 0, .5)
        o = [outline_samples(ellipsoid(*v, noise), 4, (150, 50)) for v in views]
        return s, fit(s, s.ball(), views, o, **keys)

    def error(self, s, r):
        seen = np.sin(s.up)[:, None] * np.ones_like(r)
        return float((np.abs(r - true_radius(s)) * seen).sum() / seen.sum() / H * 100)

    def test_recovers_known_shape_from_level_and_tilted_views(self):
        s, (r, _, _, left) = self.solve([(t, 0) for t in range(0, 360, 30)] + [(45, 30), (0, -30)])
        self.assertLess(self.error(s, r), .6)
        self.assertLess(left, .2)

    def test_smoothing_removes_rings_made_by_noisy_rows(self):
        noise = np.random.default_rng(0).integers(-1, 2, 300)
        rough = []
        for amount in (.0002, .01):
            s, (r, *_) = self.solve([(t, 0) for t in range(0, 360, 30)], noise, smooth_up=amount)
            rough.append(np.abs(np.diff((r - true_radius(s))[8:-14], 2, axis=0)).mean())
        self.assertLess(rough[1], .6 * rough[0])

    def test_finds_a_shifted_picture(self):
        views = [(t, 0) for t in range(0, 360, 30)]
        s = HeadSurface(H, 0, .5)
        o = [outline_samples(ellipsoid(*v), 4, (150 - 3 * (i == 3), 50)) for i, v in enumerate(views)]
        r, _, slide, _ = fit(s, s.ball(), views, o, move='slide')
        self.assertGreater(slide[3, 0], 1.5)  # held back a little on purpose
        self.assertLess(self.error(s, r), .6)

    def test_nose_is_smoothed_less_than_the_skull(self):
        s = HeadSurface(H, 0)
        up, turn = feature_smoothing(s, (.6, .75))
        i = int(np.argmin(np.abs(.45 - .45 * np.cos(s.up) - .68)))
        self.assertLess(up[i, 0], .3 * up[5, 0])
        self.assertLess(turn[i, 0], .3 * turn[i, -1])


if __name__ == '__main__':
    unittest.main()
