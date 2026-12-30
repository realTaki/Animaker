"""Shape keys on an egg with a neck: closed, open, unchanged at rest, and readable from the file."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'fit')]
import face_motion as fm  # noqa: E402
from face_openings import closed_curve, open_head, write_glb  # noqa: E402
from posed_glb import PosedGLB  # noqa: E402

H = 400.


def head():
    """An egg that runs on into a neck."""
    y = np.concatenate([200 - 200 * np.cos(np.linspace(0, .86 * np.pi, 62)), np.linspace(398, 440, 10)])
    r = np.sqrt(np.clip(1 - (y / 200 - 1) ** 2, 0, 1))
    r[62:] = np.linspace(r[61] * .98, r[61] * .96, 10)
    turn = np.arange(72) / 72 * 2 * np.pi
    return np.stack([150 * r[:, None] * np.sin(turn), np.repeat(y[:, None], 72, 1), 170 * r[:, None] * np.cos(turn)], -1)


def eye(x):
    t = np.arange(12) / 12 * 2 * np.pi
    return closed_curve(np.stack([x + 34 * np.cos(t), 210 + 20 * np.sin(t)], 1), 36)


class FaceMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        d = Path(cls.folder.name)
        cls.still, cls.moving = d / 'still.glb', d / 'moving.glb'
        parts, _ = open_head(head(), H, {'eye.R': eye(-60), 'eye.L': eye(60)}, np.array([[-24., 300], [0, 304], [24, 300]]), np.full((480, 400, 3), 230, np.uint8), -200)
        write_glb(cls.still, parts, H, 0, Image.new('RGB', (8, 8), 'white'))
        fm.make(cls.still, cls.moving, clip=True)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def head(self, path, **weights):
        return next(p.points for p in PosedGLB(path).parts(morphs={k.replace('_', '.'): v for k, v in weights.items()}) if p.name.startswith('head'))

    def opening(self, P, which):
        """Heights of the hole's edge: those of the same points in the head at rest."""
        P0, F = fm.arrays(self.still)['head']
        skin = fm.Skin(P0, F)
        rims = sorted(skin.cycles, key=lambda c: skin.points[c][:, 1].mean())
        mouth, eyes = rims[0], sorted(rims[1:], key=lambda c: skin.points[c][:, 0].mean())
        line = skin.opening({'mouth': mouth, 'R': eyes[0], 'L': eyes[-1]}[which], 1 if which == 'mouth' else 2)[0]
        first = np.unique(skin.weld, return_index=True)[1]
        edge = fm.Edge(skin.points[line])
        q = P[first][line]
        x = np.linspace(-.3, .3, 9) * np.ptp(q[:, 0]) + (q[:, 0].min() + q[:, 0].max()) / 2

        def height(side):
            s = q[side][np.argsort(q[side][:, 0])]
            return np.interp(x, s[:, 0], s[:, 1])
        return height(edge.up) - height(edge.low)

    def test_rest_is_unchanged(self):
        self.assertTrue(np.array_equal(self.head(self.still), self.head(self.moving)))

    def test_one_eye_closes_and_the_other_stays(self):
        P = self.head(self.moving, blink_R=1)
        self.assertGreater(self.opening(self.head(self.still), 'R').min(), .05)
        self.assertLess(np.abs(self.opening(P, 'R')).max(), .003)
        still = self.head(self.still)
        self.assertTrue(np.array_equal(P[still[:, 0] > 0], still[still[:, 0] > 0]))

    def test_mouth_opens_and_the_neck_stays(self):
        P, still = self.head(self.moving, mouth_open=1), self.head(self.still)
        self.assertGreater(self.opening(P, 'mouth').max(), .05)
        foot = still[:, 1] < still[:, 1].min() + 1e-4
        self.assertTrue(np.array_equal(P[foot], still[foot]))

    def test_no_crossings_or_folds_on_the_way(self):
        for name, weights in fm.TESTS.items():
            for row in fm.steps(self.moving, weights, 6):
                self.assertLessEqual(max(row['crossings'], row['folds']), 0, (name, row))

    def test_check_sees_a_lid_that_goes_too_far(self):
        with tempfile.TemporaryDirectory() as d:
            fm.make(self.still, Path(d) / 'far.glb', fm.Amounts(gap=-.02))
            self.assertGreater(fm.steps(Path(d) / 'far.glb', fm.TESTS['blink'], 3)[-1]['crossings'], 0)

    def test_clip_and_names_are_in_the_file(self):
        doc = PosedGLB(self.moving).doc
        names = {m['name'] if 'name' in m else i: m['extras']['targetNames'] for i, m in enumerate(doc['meshes']) if 'targetNames' in m.get('extras', {})}
        self.assertEqual(sorted(map(tuple, names.values())), [('blink.R', 'blink.L', 'mouth.open'), ('mouth.open',)])
        self.assertEqual(doc['animations'][0]['name'], 'blink and open')

    def test_file_with_shape_keys_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'without shape keys'):
            fm.make(self.moving, self.moving.with_name('twice.glb'))


if __name__ == '__main__':
    unittest.main()
