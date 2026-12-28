import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from section_rows import extents, loft, rows_from_views, squareness, triangles, write_glb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_report import is_clean, mesh_report, read_glb

ROWS = np.array([[0, 5, 5, -5], [40, 60, 55, -70], [90, 70, 68, -80], [140, 55, 66, -60], [170, 25, 50, -35], [200, 24, 10, -40]], float)
RIDGE = np.array([[100, 0], [115, 14], [130, 0]], float)


def mask(yaw, p=.9, ridge=RIDGE, ears=False):
    y = np.arange(201.)
    a, b = extents(ROWS, y, yaw, p, ridge)
    u = np.arange(300) - 149.5
    m = (u >= a[:, None]) & (u < b[:, None])
    if ears:
        m[80:120] |= np.abs(u) < 95
    return m


class SectionRows(unittest.TestCase):
    def fit(self):
        return rows_from_views(mask(0, ears=True), mask(90), [(78, 122)], [(99, 131)], 1, axis=150)

    def test_numbers_come_back_without_ears_and_nose(self):
        rows, ridge = self.fit()
        y = np.arange(5, 196.)
        for yaw in (0, 90):
            error = np.abs(np.array(extents(rows, y, yaw)) - extents(ROWS, y, yaw))
            self.assertLess(error.mean(), 1.5)
            self.assertLess(error.max(), 5)
        self.assertAlmostEqual(ridge[:, 1].max(), 14, delta=3)

    def test_oblique_view_settles_squareness(self):
        rows, ridge = self.fit()
        p, error = squareness(rows, mask(45), 45, ridge)
        self.assertAlmostEqual(p, .9, delta=.05)
        self.assertLess(error, 1.5)

    def test_mesh_is_closed_outward_and_carries_the_nose(self):
        rows = ROWS * [-1, 1, 1, 1]
        v, faces = loft(rows, ridge=RIDGE * [-1, 1])
        directed = Counter((a, b) for f in faces for a, b in zip(f, f[1:] + f[:1]))
        self.assertTrue(all(n == 1 and directed[b, a] == 1 for (a, b), n in directed.items()))
        volume = sum(np.dot(v[f[0]], np.cross(v[f[i]], v[f[i + 1]])) for f in faces for i in range(1, len(f) - 1))
        self.assertGreater(volume, 0)
        plain, _ = loft(rows)
        self.assertGreater((v[:, 2] - plain[:, 2]).max(), 10)

    def exported(self, *args, **kw):
        """Report on the mesh as read back from a GLB file."""
        with tempfile.TemporaryDirectory() as d:
            write_glb(Path(d) / 'head.glb', *loft(*args, **kw))
            return mesh_report(*read_glb(Path(d) / 'head.glb')['mesh/0'])

    def test_exported_heads_are_clean_solids(self):
        up = ROWS * [-1, 1, 1, 1]
        crown = np.vstack([up, [2, 0, 0, 0]])
        both = np.vstack([crown, [-215, 0, -15, -15]])
        for name, rows, points in (('open crown', up, 2), ('pointed crown', crown, 2), ('pointed both ends', both, 2)):
            for p in (.6, .82, 1, 1.2):
                r = self.exported(rows * [.001] * 4, p, ridge=RIDGE * [-.001, .001])
                self.assertTrue(is_clean(r), (name, p, r))
        one, _ = loft(crown)
        self.assertEqual(int((one[:, 1] == 2).sum()), 1)

    def test_report_sees_a_collapsed_ring(self):
        v, faces = loft(ROWS * [-1, 1, 1, 1])
        v[v[:, 1] == v[:, 1].max()] = [0, 1, 0]
        self.assertGreater(mesh_report(v, triangles(faces))['zeroArea'], 0)

    def test_line_ends_and_pinched_middles_are_rejected(self):
        for rows in ([[0, 0, 5, -5], [1, 5, 5, -5]], [[0, 5, 0, 0], [1, 5, 5, -5]], [[0, 5, 5, -5], [1, 0, 0, 0], [2, 5, 5, -5]]):
            with self.assertRaises(ValueError):
                loft(rows, levels=41)

    def test_bad_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            loft([[0, 1, 1, -1], [0, 2, 1, -1]])
        with self.assertRaises(ValueError):
            loft([[0, 1, -2, 1], [1, 2, 1, -1]])


if __name__ == '__main__':
    unittest.main()
