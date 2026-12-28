import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ('fit', 'preview')]
from ears_from_pictures import crosses, make  # noqa: E402
from mesh_report import mesh_report, read_glb  # noqa: E402
from ruler_crop import ruler_crop  # noqa: E402
from topology_gate import GLB  # noqa: E402
import ear_paint  # noqa: E402

SKIN, INK, PAPER = (240, 214, 200), (60, 30, 30), (200, 205, 210)
HALF = np.array([105., 150., 125.])  # an ellipsoid head, 300 pixels high in both pictures
EAR = np.array([165., -10.]), np.array([32., 19.])  # middle and half size, (y from the crown, z)


def oval(middle, half, count=20):
    a = np.arange(count) / count * 2 * np.pi
    return np.stack([middle[0] - half[0] * np.cos(a), middle[1] + half[1] * np.sin(a)], 1)


LOOPS = {'outer': oval(*EAR), 'hollow': oval([163, -9], [24, 12], 14), 'bowl': oval([169, -6], [12, 6], 10)}


def head_file(path, scale=.01, levels=40, around=64, shared_mesh=False):
    """Ellipsoid with a texture that has a drawn ear on both sides, and a second mesh that has to survive."""
    up, turn = np.linspace(0, np.pi, levels + 1), np.arange(around + 1) / around * 2 * np.pi
    p = np.stack([np.sin(up)[:, None] * np.sin(turn), np.cos(up)[:, None] * np.ones(around + 1), np.sin(up)[:, None] * np.cos(turn)], -1) * HALF
    p[:, -1] = p[:, 0]
    p[0], p[-1] = [0, HALF[1], 0], [0, -HALF[1], 0]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, around + 1), np.linspace(0, 1, levels + 1)[:, None]), -1)
    k = np.arange((levels + 1) * (around + 1)).reshape(levels + 1, around + 1)
    a, b, c, d = k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]
    tri = np.concatenate([np.stack([a, b, c], -1)[1:-1].reshape(-1, 3), np.stack([a, c, d], -1)[1:-1].reshape(-1, 3),
                          np.stack([a, b, c], -1)[0], np.stack([a, c, d], -1)[-1]])
    tall, wide = 400, 800
    t, f = np.meshgrid((np.arange(wide) + .5) / wide * 2 * np.pi, (np.arange(tall) + .5) / tall * np.pi)
    y, z = HALF[1] * (1 - np.cos(f)), HALF[2] * np.sin(f) * np.cos(t)
    near = np.hypot((y - EAR[0][0]) / EAR[1][0], (z - EAR[0][1]) / EAR[1][1])
    picture = np.where((np.abs(near - 1) < .1)[..., None], INK, SKIN).astype(np.uint8)
    ear_paint.write_glb(path, p.reshape(-1, 3) * scale, p.reshape(-1, 3) / np.linalg.norm(p, axis=-1).reshape(-1, 1), uv.reshape(-1, 2), tri, Image.fromarray(picture))
    # A second node: either an instance of the same glTF mesh or a separate mesh object.
    g = GLB(path)
    g.doc['nodes'] = [{'mesh': 0, 'name': 'head', 'translation': [0, 1.5, .2], 'scale': [2, 2, 2]}, {'mesh': 0 if shared_mesh else 1, 'name': 'eye', 'scale': [.1, .1, .1]}]
    if not shared_mesh:
        g.doc['meshes'].append(json.loads(json.dumps(g.doc['meshes'][0])))
    g.doc['scenes'][0]['nodes'] = [0, 1]
    text = json.dumps(g.doc).encode()
    text += b' ' * (-len(text) % 4)
    body = bytes(g.bin)
    chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(body), b'BIN\0') + body
    Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks)


def pictures(folder):
    side, front = (Image.new('RGB', (400, 360), PAPER) for _ in range(2))
    d = ImageDraw.Draw(side)
    d.ellipse((200 - HALF[2], 20, 200 + HALF[2], 320), fill=SKIN)
    for name, colour in (('outer', (250, 190, 180)), ('hollow', (220, 150, 140)), ('bowl', (190, 110, 100))):
        d.polygon([(200 - z, 20 + y) for y, z in LOOPS[name]], fill=colour)
    d = ImageDraw.Draw(front)
    for s in (-1, 1):
        d.ellipse((200 + s * 98 - 27, 20 + 133, 200 + s * 98 + 27, 20 + 197), fill=SKIN)
    d.ellipse((200 - HALF[0], 20, 200 + HALF[0], 320), fill=SKIN)
    side.save(folder / 'side.png')
    side.transpose(Image.FLIP_LEFT_RIGHT).save(folder / 'mirrored.png')
    front.save(folder / 'front.png')
    busy = np.asarray(front).copy()
    busy[:, ::7] = (20, 200, 20)
    Image.fromarray(busy).save(folder / 'busy.png')


def marks(**front):
    def spot(q):
        return [[200 - z, 20 + y] for y, z in q]
    return {'side': {'picture': 'side.png', 'crown': [200, 20], 'chin': [200, 320], 'nose': [75, 170], 'back': [325, 170], **{k: spot(q) for k, q in LOOPS.items()}},
            'front': {'picture': 'front.png', 'crown': [200, 20], 'chin': [200, 320], **front}}


class EarsFromPictures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = f = Path(cls.temp.name)
        head_file(f / 'head.glb')
        pictures(f)
        cls.checks, cls.report = cls.tool(marks(), 'out.glb')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def tool(cls, m, out=None, check=None):
        (cls.folder / 'marks.json').write_text(json.dumps(m))
        return make(cls.folder / 'marks.json', cls.folder / 'head.glb', check and cls.folder / check, out and cls.folder / out)

    def ears(self, name='out.glb'):
        """Points in pixels from the crown, x sideways."""
        v = read_glb(self.folder / name)['head/0'][0]
        return (v - [0, 1.5 + 2 * 1.5, .2]) * [50, -50, 50]

    def test_file_is_as_clean_as_before_and_good_marks_pass(self):
        self.assertEqual([t for ok, t in self.checks if not ok], [])
        v, tri = read_glb(self.folder / 'out.glb')['head/0']
        r = mesh_report(v, tri)
        self.assertEqual([r[k] for k in ('zeroArea', 'openEdges', 'overSharedEdges', 'wronglyTurnedEdges', 'folds', 'selfCrossings')], [0] * 6)
        self.assertGreater(r['volume'], 0)

    def test_ear_ends_where_the_front_picture_says(self):
        p = self.ears()
        beside = p[(p[:, 1] > 140) & (p[:, 1] < 190)]
        self.assertAlmostEqual(beside[:, 0].max(), 125, delta=2)
        self.assertAlmostEqual(beside[:, 0].min(), -125, delta=2)

    def test_other_meshes_are_kept(self):
        a, b = (read_glb(self.folder / f)['eye/0'] for f in ('head.glb', 'out.glb'))
        np.testing.assert_allclose(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_shared_mesh_instance_is_kept(self):
        source, output = (self.folder / n for n in ('shared.glb', 'shared-out.glb'))
        head_file(source, shared_mesh=True)
        marks_file = self.folder / 'shared-marks.json'
        marks_file.write_text(json.dumps(marks()))
        checks, _ = make(marks_file, source, None, output)
        self.assertEqual([t for ok, t in checks if not ok], [])
        before, after = GLB(source), GLB(output)
        self.assertEqual(before.node('head')['mesh'], before.node('eye')['mesh'])
        self.assertNotEqual(after.node('head')['mesh'], after.node('eye')['mesh'])
        self.assertEqual(before.node('eye'), after.node('eye'))
        # Node identity and transform remain unchanged; only its mesh reference may change.
        self.assertEqual({k: v for k, v in before.node('head').items() if k != 'mesh'},
                         {k: v for k, v in after.node('head').items() if k != 'mesh'})
        self.assertEqual(before.doc['scenes'], after.doc['scenes'])
        av, ai = read_glb(source)['eye/0']
        bv, bi = read_glb(output)['eye/0']
        np.testing.assert_array_equal(av, bv)
        np.testing.assert_array_equal(ai, bi)
        pa, pb = (g.doc['meshes'][g.node('eye')['mesh']]['primitives'][0] for g in (before, after))
        self.assertEqual(set(pa['attributes']), set(pb['attributes']))
        for a in pa['attributes']:
            self.assertEqual(before.values(pa['attributes'][a]), after.values(pb['attributes'][a]), a)
        self.assertEqual(before.values(pa['indices']), after.values(pb['indices']))
        ma, mb = (g.doc['materials'][p['material']] for g, p in ((before, pa), (after, pb)))
        self.assertEqual(ma, mb)

        def image_bytes(g, material):
            texture = g.doc['textures'][material['pbrMetallicRoughness']['baseColorTexture']['index']]
            image = g.doc['images'][texture['source']]
            view = g.doc['bufferViews'][image['bufferView']]
            start = view.get('byteOffset', 0)
            return bytes(g.bin[start:start + view['byteLength']])

        self.assertEqual(image_bytes(before, ma), image_bytes(after, mb))
        # The selected head still receives precisely the nominal ear result.
        a, b = (read_glb(f)['head/0'] for f in (self.folder / 'out.glb', output))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_drawn_ear_is_gone_and_the_side_picture_is_on_the_ear(self):
        g = GLB(self.folder / 'out.glb')
        doc = g.doc
        part = next(doc['meshes'][n['mesh']] for n in doc['nodes'] if n['name'] == 'head')['primitives'][0]
        at = doc['materials'][part['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
        view = doc['bufferViews'][doc['images'][doc['textures'][at]['source']]['bufferView']]
        sheet = np.asarray(Image.open(io.BytesIO(bytes(g.bin[view['byteOffset']:view['byteOffset'] + view['byteLength']]))).convert('RGB')).astype(int)
        self.assertGreater(sheet[:400].min(), 170)  # ink was 30 to 60
        self.assertLess(np.abs(sheet[400:] - [190, 110, 100]).sum(-1).min(), 30)

    def test_a_side_picture_that_faces_right_gives_the_same_ear(self):
        m = marks()
        for k, p in m['side'].items():
            m['side'][k] = 'mirrored.png' if k == 'picture' else (np.array(p) * [-1, 1] + [399, 0]).tolist()
        self.tool(m, 'mirrored.glb')
        a, b = self.ears(), self.ears('mirrored.glb')
        self.assertEqual(len(np.unique(a.round(3), axis=0)), len(np.unique(b.round(3), axis=0)))
        np.testing.assert_allclose(np.sort(a[:, 0]), np.sort(b[:, 0]), atol=.05)

    def test_traced_ears_replace_a_plain_background(self):
        with self.assertRaisesRegex(SystemExit, 'not plain'):
            self.tool(marks(picture='busy.png'))
        y = np.linspace(-1, 1, 9)
        edge = [[200 + 98 + 27 * np.sqrt(1 - t * t), 20 + 165 + 32 * t] for t in y]
        self.tool(marks(picture='busy.png', ears=[edge]), 'traced.glb')
        p = self.ears('traced.glb')
        self.assertAlmostEqual(p[(p[:, 1] > 140) & (p[:, 1] < 190), 0].max(), 125, delta=2)

    def test_bad_marks_are_named(self):
        m = marks(cheek=[[200 + 80, 170], [200 + 80, 230]])
        m['side']['outer'] = m['side']['outer'][::2]
        m['side']['bowl'][3], m['side']['bowl'][4] = m['side']['bowl'][4], m['side']['bowl'][3]
        m['side']['nose'] = [60, 170]
        wrong = ' '.join(t for ok, t in self.tool(m, check='check.png')[0] if not ok)
        for word in ('outer: 10 points', 'bowl: the points run around', 'cheek line', 'above the ears'):
            self.assertIn(word, wrong)
        with Image.open(self.folder / 'check.png') as im:
            self.assertEqual(im.height, 760)

    def test_crossing_loop(self):
        self.assertFalse(crosses(LOOPS['outer']))
        self.assertTrue(crosses(np.array([[0, 0], [1, 1], [1, 0], [0, 1.]])))

    def test_ruler_numbers_are_pixels(self):
        im = Image.new('RGB', (100, 60), 'white')
        im.putpixel((40, 20), (255, 0, 0))
        out = np.asarray(ruler_crop(im, (30, 10, 60, 40), 900)).astype(int)
        r, c = np.nonzero((out[..., 0] > 100) & (out[..., 1] < 90) & (out[..., 2] < 170))
        self.assertAlmostEqual(c.mean(), 40 + (40 + .5 - 30) * 30, delta=3)
        self.assertAlmostEqual(r.mean(), 20 + (20 + .5 - 10) * 30, delta=3)


if __name__ == '__main__':
    unittest.main()
