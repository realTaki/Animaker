import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fit'))
from turntable_angles import Turntable, follow  # noqa: E402

FRAMES, AXIS = 120, 260.


def uneven():
    t = np.arange(FRAMES) / (FRAMES - 1)
    return 360 * t - 15 * np.sin(2 * np.pi * t)


def film(front_only=False, seed=0):
    """Mirrored marks on an egg, each seen while it faces the camera, with .3 px of noise."""
    rng = np.random.default_rng(seed)
    turn, up = rng.uniform(8, 80 if front_only else 172, 40), rng.uniform(120, 420, 40)
    turn, up = np.r_[turn, -turn], np.r_[up, up]
    wide = 180 * np.sqrt(1 - ((up - 250) / 260) ** 2)
    x, z, marks = wide * np.sin(np.radians(turn)), 1.15 * wide * np.cos(np.radians(turn)), []
    for a, b, h, side in zip(x, z, up, turn):
        t = np.radians(uneven())
        seen = np.flatnonzero(np.cos(np.radians(side) - t) > .3)
        u = AXIS + a * np.cos(t) - b * np.sin(t) + rng.normal(0, .3, FRAMES)
        marks.append({int(i): (u[i], h) for i in seen})
    return marks


class TurntableAngles(unittest.TestCase):
    def test_uneven_turn_is_found_from_an_even_guess(self):
        guess = np.linspace(0, 360, FRAMES)
        self.assertGreater(np.abs(guess - uneven()).max(), 14)
        found = Turntable(film(), guess, AXIS + 20)
        self.assertLess(np.abs(found.yaw - uneven()).max(), 1.5)
        self.assertLess(abs(found.axis - AXIS), 1)
        self.assertLess(abs(found.middle), 1.5)
        self.assertTrue(found.front_supported)

    def test_invalid_and_empty_tracks_fail_before_solver(self):
        guess = np.linspace(0, 55, 15)
        for marks, message in (
            ([], 'no mark tracks'), ([{}], 'track 0 is empty'),
            ([{0: (np.nan, 20)}], 'finite'),
            ([{0: (20, np.inf)}], 'finite'),
            ([{0: (20,)}], 'finite'),
            ([{15: (20, 20)}], 'frame index'),
            ([{1.5: (20, 20)}], 'frame index'),
        ):
            with self.subTest(marks=marks):
                with self.assertRaisesRegex(ValueError, message):
                    Turntable(marks, guess, AXIS)
        with self.assertRaisesRegex(ValueError, 'finite frame angles'):
            Turntable([{0: (20, 20)}], [0, np.nan], AXIS)
        with self.assertRaisesRegex(ValueError, 'two frames per piece'):
            Turntable([{0: (20, 20)}], guess, AXIS, cuts=(1,))
        with self.assertRaisesRegex(ValueError, 'nonempty picture roster'):
            follow([], [])

    def test_short_tracks_without_frontal_support_are_untrusted(self):
        # Reproduces a misleading success: 15/15 were previously marked
        # trusted even though no track met the 20-frame symmetry criterion.
        guess = np.linspace(0, 55, 15)
        marks = [{i: (50 + 30 * np.cos(np.radians(a + k * 8)), 10 + k * 30)
                  for i, a in enumerate(guess)} for k in range(12)]
        found = Turntable(marks, guess, 50, rounds=1)
        self.assertFalse(found.front_supported)
        self.assertFalse(found.trusted().any())
        self.assertFalse(found.trusted(least=1).any())
        self.assertTrue(np.isfinite(found.yaw).all())
        self.assertEqual(found.middle, 0)

    def test_a_bare_back_is_not_trusted(self):
        found = Turntable(film(front_only=True), np.linspace(0, 360, FRAMES), AXIS)
        back = np.abs(uneven() - 180) < 15
        self.assertFalse(found.trusted()[back].any())
        front = np.minimum(uneven(), 360 - uneven()) < 40
        self.assertTrue(found.trusted()[front].all())
        self.assertLess(np.abs(found.yaw - uneven())[front].max(), 1.5)

    def test_marks_are_followed_and_not_across_a_cut(self):
        rng = np.random.default_rng(3)
        spots = np.c_[rng.uniform(60, 180, 12), np.linspace(40, 260, 12)]
        rows, cols = np.mgrid[:300, :300]
        pictures = []
        for i in range(12):
            im = np.full((300, 300), 220.)
            for u, v in spots + [3 * i, 0]:
                im -= 180 * np.exp(-((cols - u) ** 2 + (rows - v) ** 2) / 18)
            pictures.append(np.repeat(im[..., None], 3, 2).clip(0, 255).astype(np.uint8))
        inside = [np.ones((300, 300), bool)] * 12
        whole = follow(pictures, inside, closed=False)
        self.assertGreaterEqual(len(whole), 12)
        self.assertLess(max(abs(m[11][0] - m[0][0] - 33) for m in whole if 0 in m and 11 in m), .5)
        self.assertEqual(follow(pictures, inside, cuts=(6,), closed=False), [])


if __name__ == '__main__':
    unittest.main()
