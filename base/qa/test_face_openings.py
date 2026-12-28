"""Cut openings into an egg-shaped grid and read the exported file back."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'fit')]
from face_openings import Sheet, closed_curve, cut, lens, on_ink, open_head, write_glb  # noqa: E402
from mesh_report import mesh_report, read_glb  # noqa: E402

H = 400.


def egg(levels=72, turns=72):
    up, turn = np.meshgrid(np.linspace(0, .9 * np.pi, levels), np.arange(turns) / turns * 2 * np.pi, indexing='ij')
    return np.stack([150 * np.sin(up) * np.sin(turn), 200 - 200 * np.cos(up), 170 * np.sin(up) * np.cos(turn)], -1)


def eye(x):
    t = np.arange(12) / 12 * 2 * np.pi
    return closed_curve(np.stack([x + 34 * np.cos(t), 210 + 20 * np.sin(t)], 1), 36)


MOUTH = np.array([[-24., 300], [0, 304], [24, 300]])


class Openings(unittest.TestCase):
    def test_cut_leaves_the_rest_alone(self):
        grid, lines = egg(), {'eye.R': eye(-60), 'eye.L': eye(60), 'mouth': lens(MOUTH, 1.4, 24)}
        sheet = Sheet(grid)
        place, old, new, rings = cut(sheet, lines, height=H)
        P = sheet.at(place)
        P[:grid.shape[0] * grid.shape[1]] = grid.reshape(-1, 3)
        report = mesh_report(P, np.vstack([old, new]))
        self.assertEqual(report['selfCrossings'], 0)
        self.assertEqual(report['wronglyTurnedEdges'], 0)
        self.assertEqual(report['openEdges'], 36 + 36 + 24 + grid.shape[1])  # the openings and the lower end of the grid
        for name, line in lines.items():  # the opening is the drawn line
            self.assertLess(np.abs(P[rings[name][0]][:, :2] - line).max(), .3)
        new_points = P[grid.shape[0] * grid.shape[1]:]  # nothing left the surface
        self.assertLess(np.abs((new_points[:, 0] / 150) ** 2 + (new_points[:, 1] / 200 - 1) ** 2 + (new_points[:, 2] / 170) ** 2 - 1).max(), .01)

    def test_file_has_separate_clean_parts(self):
        front = np.full((440, 400, 3), 230, np.uint8)
        parts, _ = open_head(egg(), H, {'eye.R': eye(-60), 'eye.L': eye(60)}, MOUTH, front, -200)
        with tempfile.TemporaryDirectory() as d:
            write_glb(Path(d) / 'head.glb', parts, H, 0, Image.new('RGB', (8, 8), 'white'))
            read = {k.split('/')[0]: q for k, q in read_glb(Path(d) / 'head.glb').items()}
        self.assertEqual(list(read), ['head', 'eye.R', 'eye.L', 'mouth'])
        reports = {k: mesh_report(*q) for k, q in read.items()}
        for name, edges in (('head', 96), ('eye.R', 36), ('eye.L', 36), ('mouth', 24)):
            self.assertEqual([reports[name][k] for k in ('zeroArea', 'openEdges', 'wronglyTurnedEdges', 'selfCrossings')], [0, edges, 0, 0], name)
        self.assertGreater(reports['head']['volume'], 0)
        shift = np.cumsum([0] + [len(v) for v, _ in read.values()])
        together = mesh_report(np.vstack([v for v, _ in read.values()]), np.vstack([f + s for (_, f), s in zip(read.values(), shift)]))
        self.assertEqual(together['selfCrossings'], 0)

    def test_mouth_line_moves_onto_the_ink(self):
        rgb = np.full((100, 200, 3), 230, np.uint8)
        rgb[50:53, 40:90] = rgb[50:53, 110:160] = 40  # drawn with a gap in the middle
        line = on_ink(rgb, np.array([[42., 46], [100, 47], [158, 46]]), 8)
        self.assertLess(np.abs(line[:, 1] - 51).max(), 1)


if __name__ == '__main__':
    unittest.main()
