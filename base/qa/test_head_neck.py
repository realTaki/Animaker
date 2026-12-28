"""Head and neck of a known form, found again from its level outlines."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from head_neck import JoinedHead, Neck, closed_surface, head_samples, outline, read_neck, settle  # noqa: E402
from outline_surface import fit  # noqa: E402

H, FOOT, YAWS = 200, 220, list(range(0, 360, 30))
TRUE = Neck([-12, -20, 26, 0, 30, 0], FOOT, H)  # a little behind the middle, leaning


def picture(yaw):
    """Ball with radius 100 that ends at row 200, on a leaning tube."""
    y, x = np.mgrid[:FOOT, -150:150] + .5
    left, right = TRUE.edges(y[:, 0], yaw)
    return ((y - 100) ** 2 + x ** 2 < 100 ** 2) | ((y > 150) & (x > left[:, None]) & (x < right[:, None]))


class HeadNeck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.masks, cls.slides = [picture(t) for t in YAWS], [-150] * len(YAWS)
        cls.neck, cls.info = read_neck(cls.masks, YAWS, cls.slides, 203, FOOT, FOOT, H)
        s = closed_surface(H, 0)
        samples = [head_samples(m, t, -150, cls.neck, 202, 4) for m, t in zip(cls.masks, YAWS)]
        r = fit(s, s.ball(.45), [(t, 0) for t in YAWS], samples)[0]
        cls.model = JoinedHead(s, r, cls.neck, FOOT)

    def test_neck_is_found_and_the_ball_is_not_taken_for_it(self):
        for got, true in zip(self.neck.at(np.array([205., 215.])), TRUE.at(np.array([205., 215.]))):
            self.assertLess(np.abs(got - true).max(), 2)

    def test_one_clean_sheet_from_crown_to_cut(self):
        P, n = self.model.mesh(72, 72)
        self.assertEqual(P.shape, (72, 72, 3))
        self.assertTrue(np.allclose(P[-1, :, 1], FOOT))
        turned = (n[1:] * n[:-1]).sum(-1)
        self.assertGreater(turned.min(), .3)  # no fold between neighbouring rows
        self.assertGreater((n[5:30] * (P[5:30] - self.model.s.centre)).sum(-1).min(), 0)

    def test_outline_agrees_with_the_picture_and_settling_does_not_hurt(self):
        y = np.arange(20., 215, 5)

        def error(model):
            grid = model.mesh(72, 72)[0]
            return np.mean([np.abs(np.array(outline(grid, y, t)) - [np.interp(y, np.arange(FOOT) + .5, e) for e in (m.argmax(1) - 150., 150. - m[:, ::-1].argmax(1))]).mean() for t, m in zip(YAWS, self.masks)])
        before = error(self.model)
        self.assertLess(before, 3)
        self.assertLessEqual(error(settle(self.model, self.masks, YAWS, self.slides, FOOT, FOOT)), before + .05)


if __name__ == '__main__':
    unittest.main()
