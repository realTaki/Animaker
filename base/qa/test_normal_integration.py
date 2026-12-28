import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from guidance_maps import decode, depth_map, normal_map  # noqa: E402
from normal_integration import Settings, integrate, outline_limits, outline_support, seat  # noqa: E402

N = 161


def ball(radius=60., cx=0., cz=0.):
    """Mask, normals (right, up, towards the viewer) and depth of a sphere in pixels."""
    x, y = np.meshgrid(np.arange(N) + .5 - N / 2 - cx, N / 2 - np.arange(N) - .5)
    m = x * x + y * y < radius ** 2
    z = np.sqrt(np.maximum(radius ** 2 - x * x - y * y, 0))
    n = np.where(m[..., None], np.stack([x, y, z], 2) / radius, 0)
    return m, n, np.where(m, z + cz, np.nan)


def paint(n, m):
    return np.where(m[..., None], np.round((n + 1) * 127.5), 0).astype(np.uint8)


class GuidanceMaps(unittest.TestCase):
    def test_a_good_map_passes_and_each_fault_is_named(self):
        m, n, _ = ball()
        self.assertEqual(normal_map(paint(n, m))['problems'], [])
        for change, word in (([1, -1, 1], 'green'), ([-1, 1, 1], 'red'), ([1, 1, -1], 'faces away')):
            self.assertIn(word, ' '.join(normal_map(paint(n * change, m), whole=True)['problems']))
        self.assertTrue(any('not directions' in p for p in normal_map(paint(n * .3, m))['problems']))
        bowl = normal_map(paint(n * [-1, -1, 1], m))  # correct for a hollow cut off at its rim, so only a warning
        self.assertEqual((bowl['problems'], len(bowl['warnings'])), ([], 2))
        unit, length = decode(paint(n, m))
        self.assertLess(np.abs(length[m] - 1).max(), .02)
        self.assertLess(np.abs(unit - n)[m].max(), .02)

    def test_depth(self):
        m, _, z = ball()
        grey = np.where(m, 60 + 2 * np.nan_to_num(z), 0).astype(np.uint8)[..., None].repeat(3, 2)
        self.assertEqual(depth_map(grey)['problems'], [])
        self.assertIn('one grey', depth_map(np.where(m[..., None], [128] * 3, 0).astype(np.uint8))['problems'][0])
        self.assertTrue(depth_map(np.where(m[..., None], [200, 120, 90], 0).astype(np.uint8))['problems'])


class NormalIntegration(unittest.TestCase):
    def views(self, m):
        turn = lambda d: np.array([[np.cos(d), 0, -np.sin(d)], [0, 1, 0], [np.sin(d), 0, np.cos(d)]])
        return [(turn(np.radians(a)), m) for a in (0, 45, 90, -45)]

    def test_a_ball_comes_back(self):
        m, n, z = ball()
        low, high = outline_limits(self.views(m), 0)
        self.assertTrue((low[m] <= z[m] + 1.5).all() and (high[m] >= z[m] - 1.5).all())
        depth, region, info = integrate(m, n, m.astype(np.uint8), low, high)
        middle = m & (n[..., 2] > .3)
        self.assertLess(np.abs((depth - z)[middle] - np.median((depth - z)[middle])).max(), 1.)
        self.assertLess(abs(np.median((depth - z)[middle])), 6)
        self.assertLess(np.nanmax(np.abs(seat(depth, region, z) - z)[middle]), 1.)
        self.assertLess(info['slope_rms'], .1)
        fits = outline_support(self.views(m), 0, np.where(m, z, np.nan))
        self.assertLess(fits['outside_another_outline'], .01 * fits['pixels'])
        self.assertEqual(outline_support(self.views(m), 0, np.where(m, 500., np.nan))['outside_another_outline'], fits['pixels'])

    def test_a_lone_pixel_sits_on_its_upper_limit_and_a_gap_is_reported(self):
        one = np.zeros((9, 9), bool)
        one[4, 4] = True
        depth, _, info = integrate(one, np.tile([0., 0., 1.], (9, 9, 1)), one.astype(int), np.full((9, 9), -4.), np.full((9, 9), 12.))
        self.assertEqual((depth[4, 4], info['single_pixels'], info['pixels_outside_limits']), (12., 1, 0))
        m, _, _ = ball(20.)
        two = np.roll(m, 40, 1) | np.roll(m, -40, 1)  # seen from the side, two balls one behind the other
        views = [self.views(m)[0], (self.views(m)[2][0], two)]
        self.assertGreater(outline_support(views, 0, np.where(m, 0., np.nan))['limits_with_a_gap'], .9 * m.sum())

    def test_no_depth_without_a_direction_or_limits(self):
        m, n, _ = ball()
        low, high = np.where(m, -9., np.nan), np.where(m, 9., np.nan)
        blind = n.copy()
        blind[:80] = np.nan
        blind[80:90] = 0
        depth, region, info = integrate(m, blind, m.astype(int), low, high)
        self.assertFalse(np.isfinite(depth[:90]).any() or (region[:90] >= 0).any())
        self.assertEqual(info['left_out'], int(m[:90].sum()))
        for bad in (dict(normal=n * np.nan), dict(low=high, high=low), dict(low=low * np.nan), dict(labels=np.zeros((3, 3)))):
            with self.assertRaises(ValueError):
                integrate(**{**dict(mask=m, normal=n, labels=m.astype(int), low=low, high=high), **bad})

    def test_outlines_are_widened_by_exactly_what_is_asked(self):
        m, _, _ = ball()
        reach = [np.nanmax(outline_limits(self.views(m), 0, Settings(widen_px=k))[1]) for k in (0, 1, 3)]
        self.assertTrue(56 <= reach[0] < reach[1] < reach[2] < 68, reach)

    def test_a_part_in_front_needs_its_own_label(self):
        """A card 40 pixels in front of a wall, both facing us: nothing in the normals says there is a step."""
        card = np.zeros((N, N), bool)
        card[40:120, 50:110] = True
        true, normal = np.where(card, 40., 0.), np.tile([0., 0., 1.], (N, N, 1))
        for label, good in ((card.astype(int), True), (np.zeros((N, N), int), False)):
            depth, region, _ = integrate(np.ones((N, N), bool), normal, label, np.full((N, N), -100.), np.full((N, N), 100.))
            self.assertEqual(np.abs(seat(depth, region, true) - true).max() < 1e-6, good)


if __name__ == '__main__':
    unittest.main()
