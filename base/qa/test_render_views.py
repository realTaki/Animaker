"""posed_glb, render_views and morph_sweep on files whose right answer is known by hand."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mesh_report import is_clean, mesh_report, read_glb  # noqa: E402
from morph_sweep import poses, sweep  # noqa: E402
from posed_glb import Part, PosedGLB, quaternion_matrix  # noqa: E402
from render_views import Camera, draw, morph_weights, raster  # noqa: E402
from tiny_glb import ellipsoid, write  # noqa: E402

HALF = np.sqrt(.5)


def prim(p, f, **more):
    return {'attributes': {'POSITION': p}, 'indices': f.reshape(-1), **more}


class Posed(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / 'a.glb'

    def test_nodes_morphs_and_clips(self):
        p, f = ellipsoid((.1, .2, .1), 6, 8)
        up = np.zeros_like(p) + [0, 1, 0]
        write(self.path, [{'name': 'Root', 'translation': [1, 0, 0], 'children': [1]}, {'name': 'Egg', 'mesh': 0, 'scale': [2, 2, 2]}],
              [{'extras': {'targetNames': ['Up']}, 'weights': [.25], 'primitives': [prim(p, f, targets=[{'POSITION': up}])]}],
              animations=[{'name': 'Go', 'samplers': [{'input': np.array([0., 2.]), 'output': np.array([0., 1.])},
                                                      {'input': np.array([0., 2.]), 'output': np.array([[0, 0, 0, 1], [0, HALF, 0, HALF]])}],
                           'channels': [{'sampler': 0, 'target': {'node': 1, 'path': 'weights'}}, {'sampler': 1, 'target': {'node': 0, 'path': 'rotation'}}]}])
        m = PosedGLB(self.path)
        at = lambda **k: m.parts(**k)[0].points
        np.testing.assert_allclose(at(), p * 2 + [1, .5, 0], atol=1e-6)  # the file's own weight counts
        np.testing.assert_allclose(at(morphs={'Up': 1}), p * 2 + [1, 2, 0], atol=1e-6)
        half = p * 2 + [0, 1, 0]  # weight .5 and 45 degrees about the root
        np.testing.assert_allclose(at(clip='Go', time=1), half @ quaternion_matrix([0, np.sin(np.pi / 8), 0, np.cos(np.pi / 8)]).T + [1, 0, 0], atol=1e-6)
        self.assertEqual(m.clip_length('Go'), 2)
        np.testing.assert_allclose(read_glb(self.path)['Egg/0'][0], at())
        np.testing.assert_allclose(read_glb(self.path, world=False)['Egg/0'][0], p, atol=1e-7)
        for bad in ({'morphs': {'Down': 1}}, {'only': ['Hat']}, {'clip': 'Stay'}, {'turn': {'Elbow': np.eye(3)}}):
            with self.assertRaises(ValueError):
                m.parts(**bad)

    def test_skin_follows_a_turned_joint(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.]])
        back = np.tile(np.eye(4).T.reshape(1, 16), (2, 1))
        back[1, 12] = -1.  # the second joint sits at x = 1
        at = {'POSITION': p, 'JOINTS_0': np.array([[0, 1, 0, 0]] * 3), 'WEIGHTS_0': np.array([[1, 0, 0, 0], [.5, .5, 0, 0], [0, 1, 0, 0.]])}
        write(self.path, [{'name': 'Hip', 'children': [1]}, {'name': 'Knee', 'translation': [1, 0, 0]}, {'name': 'Leg', 'mesh': 0, 'skin': 0}],
              [{'primitives': [{'attributes': at}]}], skins=[{'joints': [0, 1], 'inverseBindMatrices': back}])
        m = PosedGLB(self.path)
        np.testing.assert_allclose(m.parts()[0].points, p, atol=1e-6)
        quarter = quaternion_matrix([0, 0, HALF, HALF])
        np.testing.assert_allclose(m.parts(turn={'Knee': quarter})[0].points, [[0, 0, 0], [1, 0, 0], [0, 0, 0]], atol=1e-6)

    def test_in_betweens_are_passed_on_the_way(self):
        p, f = ellipsoid(rows=4, around=6)
        shift = lambda x: {'POSITION': np.zeros_like(p) + [x, 0, 0]}
        write(self.path, [{'name': 'Lid', 'mesh': 0}], [{'extras': {'targetNames': ['A', 'B', 'C']}, 'primitives': [prim(p, f, targets=[shift(1), shift(5), shift(6)])]}])
        at, got = poses(PosedGLB(self.path), 7, ['A,B,C'])
        np.testing.assert_allclose([g[0].points[0, 0] - p[0, 0] for g in got], [0, .5, 1, 3, 5, 5.5, 6], atol=1e-6)
        at, got = poses(PosedGLB(self.path), 5, ['A,B,C'])  # even steps would miss A and B
        np.testing.assert_allclose(at, [0, .25, 1 / 3, .5, 2 / 3, .75, 1])

    def test_names_scene_and_drawing_modes(self):
        p, f = ellipsoid(rows=4, around=6)
        nodes = [{'name': 'Lid', 'mesh': 0}, {'name': 'Lid', 'mesh': 0, 'translation': [5, 0, 0]}, {'name': 'Spare', 'mesh': 0}]
        write(self.path, nodes, [{'primitives': [prim(p, f), prim(p, np.arange(4), mode=1)]}], scene=[0, 1])
        m = PosedGLB(self.path)
        names = lambda **k: [q.name for q in m.parts(**k)]
        self.assertEqual(names(), ['Lid/0', 'Lid#1/0'])  # two of one name stay apart, lines and other scenes are left out
        self.assertEqual(len(read_glb(self.path)), 2)
        self.assertEqual(list(read_glb(self.path, world=False)), ['Lid/0', 'Lid#1/0'])
        self.assertEqual(names(hide=['lid#1/0']), ['Lid/0'])
        self.assertEqual(names(only=['Lid*'], hide=['Lid#1']), ['Lid/0'])
        self.assertEqual(names(hide=['Lid/0']), ['Lid#1/0'])
        with self.assertRaises(ValueError):
            names(hide=['Lid'])  # nothing left
        write(self.path, [{'name': x, 'mesh': 0} for x in ('Lid', 'Lid', 'Lid#1')], [{'primitives': [prim(p, f)]}])
        self.assertEqual(len(read_glb(self.path)), 3)  # a name the file already uses is not given twice
        write(self.path, nodes[:1], [{'primitives': [prim(p, f, mode=5)]}])
        for world in (True, False):
            with self.assertRaises(ValueError):
                read_glb(self.path, world)

    def test_mirrored_node_stays_outward(self):
        p, f = ellipsoid()
        write(self.path, [{'name': 'Left', 'mesh': 0, 'scale': [-1, 1, 1]}], [{'primitives': [prim(p, f)]}])
        self.assertTrue(is_clean(mesh_report(*read_glb(self.path)['Left/0'])))


class Views(unittest.TestCase):
    def test_every_pixel_against_the_plain_definition(self):
        """Nearest triangle under the pixel centre, tried one by one."""
        rng = np.random.default_rng(3)
        p, f = np.c_[rng.uniform(-8, 48, (90, 2)), rng.uniform(0, 1, 90)], np.arange(90).reshape(-1, 3)
        x, y = np.meshgrid(np.arange(40) + .5, np.arange(40) + .5)
        for one_sided in (False, True):
            near, best = np.full((40, 40), -np.inf), np.full((40, 40), -1)
            for k, (a, b, c) in enumerate(p[f]):
                M = np.array([[a[0], b[0], c[0]], [a[1], b[1], c[1]], [1, 1, 1]])
                if one_sided and np.linalg.det(M) > 0:
                    continue
                w = np.einsum('ij,jyx->iyx', np.linalg.inv(M), np.stack([x, y, np.ones_like(x)]))
                z = np.einsum('i,iyx->yx', [a[2], b[2], c[2]], w)
                on = (w >= 0).all(0) & (z > near)
                near[on], best[on] = z[on], k
            hit, w, z = raster(p, f, (40, 40), one_sided, chunk=97)
            np.testing.assert_array_equal(hit, best)
            np.testing.assert_allclose(z[hit >= 0], near[best >= 0])
            np.testing.assert_allclose(w.sum(2)[hit >= 0], 1)

    def test_size_direction_and_depth(self):
        p, f = ellipsoid((.3, .5, .2), 60, 120)
        nose = Part('Nose', ellipsoid((.05, .05, .05))[0] + [0, 0, .25], ellipsoid()[1])
        parts = [Part('Head', p, f), nose]
        for yaw, half in ((0, .3), (90, .2)):
            got = draw(parts[:1], Camera([0, 0, 0], 1.25, yaw, 0, (500, 500)))
            y, x = np.nonzero(got['mask'])
            self.assertAlmostEqual((np.ptp(x) + 1) / 400, 2 * half, delta=.006)
            self.assertAlmostEqual((np.ptp(y) + 1) / 400, 1., delta=.006)
        self.assertAlmostEqual(float(np.nanmin(draw(parts[:1], Camera([0, 0, 0], 1.25, 0, 0, (500, 500)))['depth'])), 12.5 - .2, delta=.001)
        side = lambda yaw: np.nonzero(draw(parts, Camera([0, 0, 0], 1.25, yaw, 0, (300, 300)))['hit'] >= len(f))[1].mean()
        self.assertLess(side(90), 100)  # from the figure's left the nose points left in the picture
        self.assertGreater(side(-90), 200)

    def test_backs_and_hidden_edges(self):
        square = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0.]])
        front, two = np.array([[0, 1, 2], [0, 2, 3]]), Camera([0, 0, 0], 3, 180, 0, (90, 90))
        self.assertEqual(draw([Part('Card', square, front)], two)['mask'].sum(), 0)
        self.assertGreater(draw([Part('Card', square, front, True)], two)['mask'].sum(), 3000)
        self.assertGreater(draw([Part('Card', square, front)], two, cull='none')['mask'].sum(), 3000)
        away = draw([Part('Card', square, front)], two)  # not drawn at all, so no edges either
        self.assertEqual(away['wire'].sum(), 0)
        ball, g = ellipsoid((1, 1, 1), 8, 12)
        back = np.array([0, 0, 1.]) @ np.cross(ball[g[:, 1]] - ball[g[:, 0]], ball[g[:, 2]] - ball[g[:, 0]]).T < 0
        camera = Camera([0, 0, 0], 3, 0, 0, (90, 90))
        closed, half = (draw([Part('Ball', ball, t, True)], camera)['wire'] for t in (g, g[~back]))
        self.assertLess((closed & ~half).sum(), .02 * half.sum())  # hidden edges stay hidden up to the outline
        behind = Part('Small', square * .5 - [0, 0, 1], front)
        ahead = Part('Small', square * .5 + [0, 0, 1], front)
        camera = Camera([0, 0, 0], 3, 0, 0, (90, 90))
        self.assertEqual(draw([Part('Card', square, front), behind], camera, wire={'Small'})['wire'].sum(), 0)
        self.assertGreater(draw([Part('Card', square, front), ahead], camera, wire={'Small'})['wire'].sum(), 100)

    def test_command(self):
        p, f = ellipsoid((.3, .5, .2))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write(d / 'a.glb', [{'name': 'Head', 'mesh': 0}], [{'primitives': [prim(p, f)]}])
            run = [sys.executable, '-B', str(HERE / 'render_views.py'), str(d / 'a.glb')]
            subprocess.run([*run, str(d / 'o'), '--yaw', '0,-45', '--pixels', '200', '--passes', 'mask,clay,wire,parts,depth'], check=True, capture_output=True)
            views = json.loads((d / 'o' / 'views.json').read_text())['views']
            self.assertEqual([v['yaw_deg'] for v in views], [0, -45])
            write(d / 'b.glb', [{'name': 'Head', 'mesh': 0, 'scale': [2, 1, 1]}], [{'primitives': [prim(p, f)]}])
            again = [*run[:-1], str(d / 'b.glb'), str(d / 'o2')]
            subprocess.run([*again, '--like', str(d / 'o' / 'views.json')], check=True, capture_output=True)
            same = json.loads((d / 'o2' / 'views.json').read_text())['views']
            camera = lambda v: {k: v[k] for k in ('yaw_deg', 'pitch_deg', 'target_m', 'picture_height_m', 'pixels', 'distance_m')}
            self.assertEqual([camera(v) for v in same], [camera(v) for v in views])
            self.assertNotEqual(subprocess.run([*again, '--frame', '0,0,0,1'], capture_output=True).returncode, 0)
            for v in views:
                self.assertEqual(int((np.array(Image.open(d / 'o' / v['files']['mask'])) > 0).sum()), v['foreground_pixels'])
                self.assertEqual(int(np.isfinite(np.load(d / 'o' / v['files']['depth'])).sum()), v['foreground_pixels'])
        with self.assertRaises(ValueError):
            morph_weights(['Blink'])


class Sweep(unittest.TestCase):
    def test_a_crossing_only_on_the_way_is_found(self):
        """A pin that starts behind a plate and ends past its rim crosses it only in between."""
        plate = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0.]])
        pin = np.array([[-3, 0, -.5], [-3, .1, -.5], [-3, 0, .5]])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'a.glb'
            write(path, [{'name': 'Plate', 'mesh': 0}, {'name': 'Pin', 'mesh': 1}],
                  [{'primitives': [prim(plate, np.arange(3))]},
                   {'extras': {'targetNames': ['Slide']}, 'primitives': [prim(pin, np.arange(3), targets=[{'POSITION': np.zeros((3, 3)) + [6, 0, 0]}])]}])
            _, both = poses(PosedGLB(path), 13, ['Slide'])
            got = sweep(both)
            self.assertEqual([s['new'] for s in (got['steps'][0], got['steps'][6], got['steps'][-1])], [0, 1, 0])
            self.assertEqual(got['steps'][6]['new_pairs'], {'Pin/0 x Plate/0': [[0, 0]]})
            self.assertEqual(got['tested_triangles'], 1)
            run = [sys.executable, '-B', str(HERE / 'morph_sweep.py'), str(path), '--morph', 'Slide', '--check']
            self.assertEqual(subprocess.run(run, capture_output=True).returncode, 1)
        self.assertEqual(got['steps'][6]['gone_pairs'], {})
        with self.assertRaises(ValueError):
            sweep([both[0], both[0]])
        mixed = [Part(q.name, q.points, q.triangles[:, [1, 2, 0]]) for q in both[6]]
        with self.assertRaises(ValueError):
            sweep([both[0], mixed])

    def test_neighbours_across_a_split_seam_are_counted_apart(self):
        a, b = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), np.array([[0, 0, 0], [1, 1, 0], [-1, 1, .5]])
        pose = lambda z: [Part('Sheet/0', np.vstack([a, b + [[0, 0, 0], [0, 0, z], [0, 0, -z]]]), np.arange(6).reshape(2, 3))]
        got = sweep([pose(.1), pose(.4), pose(-.6), pose(1.5)])['steps']
        self.assertTrue(all(s['new'] == s['new_across_seams'] for s in got))
        self.assertGreater(max(s['new'] for s in got), 0)


if __name__ == '__main__':
    unittest.main()
