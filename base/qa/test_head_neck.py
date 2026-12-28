"""Head and neck of a known form, found again from its level outlines."""
import sys
import unittest
import warnings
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


class NeckInputGuards(unittest.TestCase):
    def test_missing_frontal_and_rear_width_rejected_without_optimizer_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with self.assertRaisesRegex(ValueError, 'visible frontal or rear neck width'):
                read_neck([picture(90), picture(270)], [90, 270], [-150, -150], 203, FOOT, FOOT, H)
            head_only = picture(0)
            head_only[H:] = False  # the front has no neck at the requested width row
            with self.assertRaisesRegex(ValueError, 'visible frontal or rear neck width'):
                read_neck([head_only, picture(90)], [0, 90], [-150, -150], 203, FOOT, FOOT, H)

    def test_one_unobserved_frontal_width_does_not_change_valid_fit(self):
        masks, slides = [picture(t) for t in YAWS], [-150] * len(YAWS)
        a, ai = read_neck(masks, YAWS, slides, 203, FOOT, FOOT, H)
        b, bi = read_neck(masks + [np.zeros_like(masks[0])], YAWS + [0], slides + [-150], 203, FOOT, FOOT, H)
        np.testing.assert_array_equal(a.q, b.q)
        self.assertEqual(ai, bi)

    def test_unusable_outline_rows_rejected_without_dividing_by_zero(self):
        mask = np.zeros_like(picture(0))
        for row in range(FOOT - 40, FOOT):
            left = 100 + 2 * (row - (FOOT - 40))
            mask[row, left:left + 40] = True  # width exists, but no row satisfies the derivative support gate
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with self.assertRaisesRegex(ValueError, 'no usable outline rows'):
                read_neck([mask], [0], [-150], 203, FOOT, FOOT, H)

    def test_invalid_neck_crop_and_roster_rejected(self):
        with self.assertRaisesRegex(ValueError, 'within every input mask'):
            read_neck([picture(0)[:H]], [0], [-150], 203, FOOT, FOOT, H)
        with self.assertRaisesRegex(ValueError, 'nonempty matching set'):
            read_neck([picture(0)], [], [-150], 203, FOOT, FOOT, H)


if __name__ == '__main__':
    unittest.main()
