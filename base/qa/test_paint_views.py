import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from paint_views import paint, project  # noqa: E402

H, SKIN, SHADE, INK = 300, (240, 220, 205), (205, 160, 150), (30, 25, 40)


class PaintViews(unittest.TestCase):
    """An egg-shaped head with one eye per side. The side pictures draw that eye 12 pixels too far back."""

    @classmethod
    def setUpClass(cls):
        up, around = np.linspace(.02, .93 * np.pi, 240)[:, None], np.arange(360) / 180 * np.pi
        d = np.stack([np.sin(up) * np.sin(around), -np.cos(up) * np.ones(360), np.sin(up) * np.cos(around)], -1)
        cls.n, size = d, np.array([110, 152, 120])
        cls.P = d * size + [0, 150, 0]
        yy, xx = np.mgrid[:H, :400]
        cls.pictures = {}
        for yaw, wide, eye in ((0, 110, (-62, 62)), (90, 120, (-90 + 12,)), (180, 110, ()), (270, 120, (90 - 12,))):
            mask = ((xx - 200) / wide) ** 2 + ((yy - 150) / 152) ** 2 < 1
            rgb = np.full((H, 400, 3), 255, np.uint8)
            rgb[mask] = SKIN
            if yaw != 0:
                rgb[mask & (yy > 262)] = SHADE
            for u in eye:
                rgb[((xx - 200 - u) / (30 if yaw == 0 else 14)) ** 2 + ((yy - 165) / 12) ** 2 < 1] = INK
            cls.pictures[yaw] = (rgb, mask, -200)

    def head(self, **options):
        return paint(*(self.P[..., k] for k in range(3)), self.n, H, self.pictures, .7, **options)

    def eyes(self, colour):
        """Dark points of the ring at eye height, on the +x side, as runs."""
        ring = colour[int(np.argmin(np.abs(self.P[:, 0, 1] - 165)))]
        dark = ring[:180].mean(-1) < 120
        return int((np.diff(np.r_[False, dark, False].astype(int)) == 1).sum()), int(dark.sum())

    def test_empty_or_eroded_empty_mask_never_samples_background(self):
        rgb = np.full((40, 40, 3), 230, np.uint8)
        rgb[-1] = (12, 44, 211)
        small = np.zeros((40, 40), bool)
        small[16:24, 16:24] = True
        rgb[small] = (180, 100, 90)
        x, y, z = (np.array([v], float) for v in (18, 18, 0))
        for mask in (np.zeros_like(small), small):
            with self.assertRaisesRegex(ValueError, 'no usable interior'):
                project(rgb, mask, 0, x, y, z, 0)
        with self.assertRaisesRegex(ValueError, 'matching 2-D mask'):
            project(rgb, small[:20], 0, x, y, z, 0)
        bad = small.astype(float)
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'mask must be finite'):
            project(rgb, bad, 0, x, y, z, 0)

    def test_supported_interior_extends_colour_not_background(self):
        rgb = np.full((40, 40, 3), 230, np.uint8)
        mask = np.zeros((40, 40), bool)
        mask[6:34, 6:34] = True
        rgb[mask] = (180, 100, 90)
        x = np.array([1, 18, 39], float)
        y, z = np.full(3, 18.), np.zeros(3)
        np.testing.assert_array_equal(project(rgb, mask, 0, x, y, z, 0),
                                      np.tile((180, 100, 90), (3, 1)))

    def test_eye_comes_from_the_front_picture_only(self):
        whole = self.eyes(self.head(join=85, one_eye=False, flat_shade=False))
        old, new = self.eyes(self.head(join=30, one_eye=False, flat_shade=False)), self.eyes(self.head())
        self.assertNotEqual(old[1], whole[1])
        self.assertEqual(new[0], 1)
        self.assertLessEqual(abs(new[1] - whole[1]), 2)

    def test_underside_gets_the_neck_shade(self):
        under = (self.n[..., 1] > .93) & (np.abs(np.degrees(np.arctan2(self.n[..., 0], self.n[..., 2]))) < 40)
        self.assertLess(np.abs(self.head()[under] - SHADE).max(), 12)

    def test_shade_starts_at_the_chin_not_under_the_nose(self):
        P, up = self.P.copy(), np.arange(240) / 239
        nose = np.exp(-((up - .74) / .012) ** 2)[:, None] * np.exp(-(self.P[..., 0] / 12) ** 2) * (self.P[..., 2] > 0)
        P[..., 2] += 25 * nose
        n = np.cross(np.gradient(P, axis=0), np.roll(P, -1, 1) - np.roll(P, 1, 1))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        n *= np.sign((n * self.n).sum())
        colour = paint(*(P[..., k] for k in range(3)), n, H, self.pictures, .7)
        self.assertGreater(int((n[170:200, 0, 1] > .8).sum()), 3)
        self.assertLess(np.abs(colour[186:196, 0] - SKIN).max(), 5)

    def test_no_shadow_is_invented(self):
        plain = {yaw: (np.where((rgb == SHADE).all(-1)[..., None], np.uint8(SKIN), rgb), mask, slide) for yaw, (rgb, mask, slide) in self.pictures.items()}
        colour = paint(*(self.P[..., k] for k in range(3)), self.n, H, plain, .7)
        self.assertLess(np.abs(colour[200:] - SKIN).max(), 3)


if __name__ == '__main__':
    unittest.main()
