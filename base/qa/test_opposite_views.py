import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opposite_views import check, crop_panel
from sheet_overlay import compare


def figure(hook=1, nose=1, width=1.0):
    """Head with a nose bump and a hooked cowlick, on paper; +1 points right."""
    im = Image.new('RGB', (300, 400), (250, 245, 235))
    d = ImageDraw.Draw(im)
    r = 90 * width
    d.ellipse((150 - r, 110, 150 + r, 330), fill=(240, 220, 170), outline=(40, 30, 30), width=3)
    x = 150 + nose * r
    d.polygon([(x - nose * 12, 200), (x + nose * 60, 235), (x - nose * 12, 260)], fill=(240, 220, 170))
    d.line([(150, 118), (150 + hook * 26, 85), (150 + hook * 22, 60), (150 - hook * 12, 48)], fill=(40, 30, 30), width=9)
    return im


class OppositeViews(unittest.TestCase):
    def run_pair(self, a, b):
        full = (0, 0, 1, 1)
        return check(crop_panel(a, full), crop_panel(b, full), head_zone=.7)

    def test_true_opposite_view_is_consistent(self):
        r = self.run_pair(figure(), figure(hook=-1, nose=-1))
        self.assertEqual((r['part']['verdict'], r['whole']['verdict']), ('consistent', 'consistent'))

    def test_repeated_panel_is_a_conflict(self):
        r = self.run_pair(figure(), figure())
        self.assertEqual((r['part']['verdict'], r['whole']['verdict']), ('conflict', 'conflict'))

    def test_part_flip_is_found_when_the_head_is_right(self):
        r = self.run_pair(figure(), figure(hook=1, nose=-1))
        self.assertEqual((r['part']['verdict'], r['whole']['verdict']), ('conflict', 'consistent'))


class SheetOverlay(unittest.TestCase):
    def test_same_figure_matches_after_rescale(self):
        a = figure()
        _, n = compare(a, a.resize((450, 600)), height=300, width=300)
        self.assertGreater(n['outline_iou'], .97)

    def test_width_error_is_not_scaled_away(self):
        board, n = compare(figure(), figure(width=1.25), height=300, width=360)
        self.assertLess(n['outline_iou'], .9)
        self.assertEqual(board.size, (4 * 360, 320))
        self.assertTrue((np.asarray(board) == (225, 0, 40)).all(axis=2).any())


if __name__ == '__main__':
    unittest.main()
