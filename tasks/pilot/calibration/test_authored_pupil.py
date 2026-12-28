"""Independent visibility tests for the Pilot-specific dark-core measurement."""
import unittest

import numpy as np

from .measure_authored_eyes import pupil_observations


class AuthoredPupil(unittest.TestCase):
    def test_bounded_core_and_hidden_profile(self):
        iris = {'center': [25, 25], 'box': [9, 8, 40, 43]}
        rgb = np.full((54, 54, 3), [138, 185, 234], dtype=np.uint8)
        rgb[18:30, 22:30] = [36, 48, 78]
        observations = pupil_observations(rgb, iris)
        self.assertEqual([o['span'] for o in observations], [[8, 12]]*3)
        self.assertEqual([o['areaPx'] for o in observations], [96]*3)
        # The same dark pixels clipping a narrow side-on iris are not a
        # defensible measurement of the complete pupil at that viewpoint.
        self.assertEqual(pupil_observations(rgb, {**iris, 'box':[21,8,32,43]}), [])
        rgb[:] = [247, 243, 241]
        self.assertEqual(pupil_observations(rgb, iris), [])
