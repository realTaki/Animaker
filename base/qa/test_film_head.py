"""Notes read off a small drawn film: rows, warnings, and the mouth line that finds its ink."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from face_openings import on_ink  # noqa: E402
from film_head import Film, cheeks, jumps, shares, warnings  # noqa: E402

SKIN, DARK = (205, 225, 245), (30, 30, 40)
EYES = {'eye.R': 115, 'eye.L': 185}


def loop(x):
    t = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    return np.stack([x + 18 * np.cos(t), 150 + 14 * np.sin(t)], 1).tolist()


NOTES = {'film': 'turn.avi', 'turn': [[0, 0], [1, 90]],
         'front': {'frame': 0, 'chin': 240, 'ear': [140, 180], 'mouth': [[135, 205], [150, 205], [165, 205]], 'cheek.R': [[70, 135], [72, 160], [80, 185], [92, 205]], **{n: loop(x) for n, x in EYES.items()}},
         'side': {'frame': 1, 'ear': [138, 184], 'nose': [140, 212], 'throat': 262, 'nape': 262, 'cut': 268}}


def drawn(side):
    im = np.full((300, 300, 3), 240, np.uint8)
    cv2.rectangle(im, (125, 180), (175, 299), SKIN, -1)
    if side:  # the face looks to the left
        cv2.ellipse(im, (150, 130), (90, 90), 0, 0, 360, SKIN, -1)
        cv2.fillPoly(im, [np.array([[62, 140], [50, 175], [66, 185], [70, 225], [85, 239], [130, 225], [190, 190]])], SKIN)
    else:
        cv2.ellipse(im, (150, 140), (80, 100), 0, 0, 360, SKIN, -1)
        for x in EYES.values():
            cv2.ellipse(im, (x, 150), (20, 16), 0, 180, 360, DARK, 4)
        cv2.line(im, (135, 205), (165, 205), DARK, 2)
    return im


class FilmHead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        out = cv2.VideoWriter(str(Path(cls.folder.name) / 'turn.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 24, (300, 300))
        for side in (False, True):
            out.write(drawn(side))
        out.release()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def told(self, **change):
        notes = copy.deepcopy(NOTES)
        for key, new in change.items():
            notes[key] = {**notes[key], **new} if isinstance(new, dict) else new
        return ' '.join(warnings(notes, Film(notes, self.folder.name)))

    def test_ear_covers_both_frames(self):
        ear = shares(NOTES, Film(NOTES, self.folder.name))['ear']
        np.testing.assert_allclose(ear, [98 / 200, 144 / 200], atol=.012)

    def test_good_notes_pass_and_wrong_ones_are_named(self):
        self.assertEqual(self.told(), '')
        self.assertIn('turn:', self.told(turn=[[0, 0], [1, -90]]))
        self.assertIn('chin:', self.told(front={'chin': 252}))
        self.assertIn('eyes:', self.told(front={'eye.R': NOTES['front']['eye.L'], 'eye.L': NOTES['front']['eye.R']}))
        self.assertIn('mouth:', self.told(front={'mouth': [[135, 190], [150, 190], [165, 190]]}))
        self.assertIn('more points', self.told(front={'eye.R': NOTES['front']['eye.R'][::3]}))

    def test_cheek_line(self):
        bare = {**NOTES, 'front': {k: v for k, v in NOTES['front'].items() if k != 'cheek.R'}}
        self.assertIn('too wide beside the ears', ' '.join(warnings(bare, Film(bare, self.folder.name))))
        film = Film(NOTES, self.folder.name)
        both = {**NOTES, 'front': {**NOTES['front'], 'cheek.L': [[240, 135], [238, 160], [230, 185], [218, 205]]}}
        one, two = cheeks(NOTES, film, -150, 200), cheeks(both, film, -150, 200)
        self.assertAlmostEqual(one[0, 0], 80)
        self.assertAlmostEqual(two[0, 0], 85)

    def test_missing_frame_is_named(self):
        with self.assertRaisesRegex(ValueError, 'frame 2'):
            Film({**NOTES, 'turn': [[0, 0], [5, 360]]}, self.folder.name)


class Mouth(unittest.TestCase):
    def test_line_moves_to_the_ink_also_from_its_edge(self):
        rgb = np.full((60, 120, 3), 220, np.uint8)
        x = np.arange(20, 100)
        for k in range(2):
            rgb[(30 + 4 * ((x - 60) / 40) ** 2).astype(int) + k, x] = 40
        for off in (-6, -3, 0, 3, 6):  # at 6 only a part of the ink is within reach
            line = on_ink(rgb, np.array([[20, 32. + off], [60, 32 + off], [99, 32 + off]]), 6)
            self.assertLess(np.abs(line[:, 1] - 31 - 4 * ((line[:, 0] - 60) / 40) ** 2).max(), 2.5, off)

    def test_without_ink_the_line_stays(self):
        line = on_ink(np.full((60, 120, 3), 220, np.uint8), np.array([[20, 30.], [99, 30.]]), 6)
        np.testing.assert_allclose(line[:, 1], 30)


class Jump(unittest.TestCase):
    def test_only_the_jump_is_found(self):
        film = Film.__new__(Film)
        film.first, film.pictures = 5, []
        for x in [*range(40, 80, 2), *range(200, 240, 2)]:
            im = np.full((300, 300, 3), 240, np.uint8)
            cv2.circle(im, (x, 150), 30, DARK, -1)
            film.pictures.append(im)
        self.assertEqual(jumps(film), [25])


if __name__ == '__main__':
    unittest.main()
