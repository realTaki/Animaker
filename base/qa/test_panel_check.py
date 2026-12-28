import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel_check import check, report  # noqa: E402
from posed_glb import Part  # noqa: E402
from render_views import Camera, draw  # noqa: E402
from tiny_glb import ellipsoid  # noqa: E402


def figure(wide=1.):
    """Head, body and a nose; `wide` stretches the body only."""
    p, f = ellipsoid((.25 * wide, .5, .15), 40, 60)
    q, g = ellipsoid((.14, .15, .14))
    n, h = ellipsoid((.03, .03, .08))
    return [Part('Body', p + [0, .5, 0], f), Part('Head', q + [0, 1.1, 0], g), Part('Nose', n + [0, 1.1, .15], h)]


def sheet(parts, yaws, pixels=900):
    tiles = [draw(parts, Camera([0, .625, 0], 1.6, y, 0, (pixels, pixels)))['mask'] for y in yaws]
    return Image.fromarray(np.where(np.hstack(tiles)[..., None], 90, 255).astype(np.uint8).repeat(3, 2))


class PanelCheck(unittest.TestCase):
    boxes = [(0, [0, 0, .5, 1]), (90, [.5, 0, 1, 1])]

    def test_the_same_figure_has_no_error(self):
        got, laid, tiles = check(sheet(figure(), (0, 90)), self.boxes, figure())
        for v in got:
            self.assertGreater(v['iou'], .98)
            self.assertLess(max(abs(b['width_error_pct']) for b in v['bands']), .8)
        self.assertEqual(len(tiles), 2)
        self.assertAlmostEqual(laid['model_metres_for_100_pct'], 1.25, delta=.01)

    def test_what_the_registration_hides_is_written_down(self):
        short = sheet(figure(), (0, 90))
        cut = np.array(short)
        cut[750:, 900:] = 255  # the side panel lost its feet; its own sole then sits higher
        got, laid, _ = check(Image.fromarray(cut), self.boxes, figure())
        self.assertLess(laid['views'][1]['drawn_height_pct'], laid['views'][1]['model_height_pct'] - 3)
        self.assertIn('check pose, crop or lines', report(got, laid))

    def test_a_wide_body_is_reported_with_sign_and_size_where_it_is(self):
        got, laid, _ = check(sheet(figure(), (0, 90)), self.boxes, figure(1.2))
        front, side = got
        by = {b['from_pct']: b['width_error_pct'] for b in front['bands']}
        self.assertAlmostEqual(by[60], .1 / 1.25 * 100, delta=.8)  # 2 x .25 m x 20% on 1.25 m
        self.assertLess(abs(by[0]), .8)
        self.assertLess(max(abs(b['width_error_pct']) for b in side['bands']), .8)
        self.assertIn('too wide', report(got, laid))

    def test_a_panel_that_looks_the_other_way_is_named(self):
        got, laid, _ = check(sheet(figure(), (0, -90)), self.boxes, figure())
        self.assertIn('fits yaw -90 better', report(got, laid))
        got, laid, _ = check(sheet(figure(), (0, 90)), self.boxes, figure())
        self.assertNotIn('better', report(got, laid))

    def test_named_lines_give_the_scale_when_the_panel_is_a_bust(self):
        whole = sheet(figure(), (0, 90))
        bust = whole.crop((0, 0, whole.width, 540))  # ends in the body, 1.6 m = 900 px
        row = lambda y: (450 - (y - .625) * 900 / 1.6) / 540
        got, laid, _ = check(bust, self.boxes, figure(), (row(1.25), row(.6)), (1.25, .6))
        for v in got:
            self.assertGreater(v['iou'], .97)
            self.assertLess(max(abs(b['width_error_pct']) for b in v['bands']), 1.2)


if __name__ == '__main__':
    unittest.main()
