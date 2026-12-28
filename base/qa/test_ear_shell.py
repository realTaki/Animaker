import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from ear_paint import ear_offset, without_ears, write_head  # noqa: E402
from ear_shell import add_ears, cut, ear_rings, inside_loop, side_of, strip, turned  # noqa: E402
from mesh_report import is_clean, mesh_report, read_glb  # noqa: E402
from outline_surface import HeadSurface, drawn_line, fit, outline_samples  # noqa: E402

H, HALF = 300, np.array([105., 150., 125.])  # an ellipsoid head, crown at y = 0


def oval(y, z, high, wide, count=24):
    a = np.arange(count) / count * 2 * np.pi
    return np.stack([y - high * np.cos(a), z + wide * np.sin(a)], 1)


LOOPS = oval(165, -10, 32, 19), oval(163, -9, 24, 12), oval(172, -4, 12, 7)


def ball(levels=40, around=64):
    up, turn = np.linspace(0, np.pi, levels + 1)[1:-1, None], np.arange(around) / around * 2 * np.pi
    p = np.stack([np.sin(up) * np.sin(turn), -np.cos(up) * np.ones(around), np.sin(up) * np.cos(turn)], -1) * HALF + [0, HALF[1], 0]
    v, body = strip(p)
    top = np.stack([np.arange(1, around + 1) % around, np.arange(around), np.full(around, len(v))], 1)
    return np.concatenate([v, [[0, 0, 0]]]), np.concatenate([body, top])[:, ::-1]


def reach(y):
    """Front picture: the ear stands out by up to 22 pixels."""
    t = np.clip((np.asarray(y, float) - 133) / 64, 0, 1)
    return HALF[0] * np.sqrt(np.maximum(1 - (np.asarray(y) / HALF[1] - 1) ** 2, 0)) + 22 * np.sin(np.pi * t) ** .7


def report(v, tri):
    return mesh_report(v * [1, -1, 1], tri)


class EarShell(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.tri = ball()
        cls.out = add_ears(cls.v, cls.tri, lambda v, t: ear_rings(v, t, *LOOPS, reach))

    def test_head_and_ears_are_one_clean_surface(self):
        self.assertTrue(is_clean(report(self.v, self.tri)))
        r = report(*self.out[:2])
        self.assertTrue(is_clean(r), r)

    def test_ears_are_mirror_images(self):
        v, _, part = self.out
        a, b = v[(part >= 0) & (part < 100)], v[part >= 100]
        np.testing.assert_allclose(a * [-1, 1, 1], b, atol=1e-6)

    def test_ear_follows_both_pictures(self):
        v, _, part = self.out
        ear = v[(part >= 4) & (part < 100)]
        size = np.ptp(LOOPS[0][:, 0])
        np.testing.assert_allclose(ear[:, 1:].min(0), LOOPS[0].min(0), atol=.03 * size)
        np.testing.assert_allclose(ear[:, 1:].max(0), LOOPS[0].max(0), atol=.03 * size)
        for y in (150, 165, 180):
            self.assertAlmostEqual(ear[np.abs(ear[:, 1] - y) < 3, 0].max(), reach(y), delta=.05 * size)

    def test_only_the_root_touches_the_head(self):
        v, _, part = self.out
        for ring, touching in ((0, True), (1, True), (3, False), (6, False), (12, False)):
            p = v[part == ring]
            gap = p[:, 0] - side_of(self.v, self.tri, p[:, 1:])
            self.assertTrue((np.abs(gap) < 1e-6).all() if touching else (gap > 0).all(), ring)

    def test_works_on_a_head_with_other_triangles(self):
        for levels, around in ((31, 90), (40, 70)):  # the second one folded over when the gap was sewn greedily
            v, tri = ball(levels, around)
            self.assertTrue(is_clean(report(*add_ears(v, tri, lambda a, b: ear_rings(a, b, *LOOPS, reach))[:2])))

    def test_hole_has_one_edge_around_the_loop(self):
        kept, hole = cut(self.v, self.tri, LOOPS[0])
        self.assertLess(len(kept), len(self.tri))
        self.assertTrue(inside_loop(LOOPS[0], self.v[hole][:, 1:]).all())
        self.assertEqual(turned(LOOPS[0]), -turned(LOOPS[0][::-1]))

    def test_loop_that_misses_the_middle_is_refused(self):
        with self.assertRaises(ValueError):
            ear_rings(self.v, self.tri, LOOPS[0], oval(140, -20, 4, 4), LOOPS[2], reach)


class EarPaint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = HeadSurface(H, 0, .5)
        up, turn = np.meshgrid(np.linspace(cls.s.up[0], cls.s.up[-1], 200), np.arange(360) / 180 * np.pi, indexing='ij')
        d = np.stack([np.sin(up) * np.sin(turn), -np.cos(up), np.sin(up) * np.cos(turn)], -1)
        cls.P = d / np.linalg.norm(d / HALF, axis=-1, keepdims=True) + [0, HALF[1], 0]

    def ink(self, loop, colour=(240, 220, 205)):
        c = np.full((*self.P.shape[:2], 3), 0.) + colour
        c[inside_loop(self.P[..., 1:].reshape(-1, 2), loop).reshape(self.P.shape[:2])] = (20, 20, 20)
        return c

    def test_painted_ear_is_removed_and_the_face_is_kept(self):
        c = self.ink(LOOPS[0])
        c[self.P[..., 2] > 80] = (10, 90, 200)
        clean = without_ears(c, *np.moveaxis(self.P, -1, 0), LOOPS[0])
        self.assertGreater(clean[self.P[..., 2] < 60].min(), 150)
        np.testing.assert_array_equal(clean[self.P[..., 2] > 80], c[self.P[..., 2] > 80])

    def test_finds_the_ear_of_the_other_side(self):
        y, x = np.mgrid[:H, :400]
        rgb = np.full((H, 400, 3), 230, np.uint8)
        at = np.stack([y, x - 200], -1).reshape(-1, 2)
        moved = LOOPS[0] + [6, -14]
        line = inside_loop(at, moved) & ~inside_loop(at, moved.mean(0) + (moved - moved.mean(0)) * .9)
        rgb[line.reshape(H, 400)] = 30
        dy, dz = ear_offset(LOOPS[0], rgb, H, -200)
        self.assertLess(abs(dy - 6) + abs(dz + 14), 5)

    def test_written_file_is_clean_and_carries_the_ear_picture(self):
        v, tri = ball()
        v, tri, part = add_ears(v, tri, lambda a, b: ear_rings(a, b, *LOOPS, reach))
        rgb = np.full((H, 400, 3), 255, np.uint8)
        with tempfile.TemporaryDirectory() as d:
            write_head(Path(d) / 'a.glb', v, tri, part, self.s, self.ink(LOOPS[0] * 0), (rgb, -200), LOOPS[0])
            points, faces = read_glb(Path(d) / 'a.glb')['head/0']
            self.assertTrue(is_clean(mesh_report(points, faces)))
            self.assertEqual(len(faces), len(tri))
            self.assertAlmostEqual(np.ptp(points[:, 1]), np.ptp(v[:, 1]) / H, places=5)
            with self.assertRaises(ValueError):
                write_head(Path(d) / 'b.glb', v, tri, part, self.s, self.ink(LOOPS[0]), (rgb[:180], -200), LOOPS[0])


class CheekLine(unittest.TestCase):
    def test_line_inside_the_picture_corrects_a_skipped_width(self):
        """The ear rows of every outline are skipped. A drawn line 6 pixels further in must still count there."""
        y, x = np.mgrid[:H + 60, :400] + .5
        views, samples = [(t, 0) for t in range(0, 360, 30)], []
        for t, _ in views:
            half = np.hypot(HALF[0] * np.cos(np.radians(t)), HALF[2] * np.sin(np.radians(t)))
            m = ((x - 200) / half) ** 2 + ((y - 20) / HALF[1] - 1) ** 2 < 1
            m[20 + H - 12:] = False
            samples.append(outline_samples(m, 6, (200, 20)))
        s = HeadSurface(H - 12, 0, .5)

        def skip(X):
            return (X[:, 1] > 120) & (X[:, 1] < 200)
        line = drawn_line([(HALF[0] * np.sqrt(1 - (h / HALF[1] - 1) ** 2) - 6, h) for h in (135, 150, 165, 180)])

        def width(views, samples):
            r = fit(s, s.ball(), views, samples, skip=skip)[0]
            P = s.points(r)[0]
            return P[np.abs(P[:, 1] - 158) < 6, 0].max()
        without, with_line = width(views, samples), width([*views, (0, 0), (0, 0)], [*samples, line, line])
        self.assertLess(abs(with_line - (HALF[0] - 6)), .5 * abs(without - (HALF[0] - 6)))


if __name__ == '__main__':
    unittest.main()
