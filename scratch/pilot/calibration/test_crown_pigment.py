import unittest

import numpy as np

from .score_crown_pigment import sample


class CrownPigment(unittest.TestCase):
    def test_only_observed_outer_sheet_counts(self):
        art=np.zeros((502,492,3),np.uint8)
        art[70:90,100:120]=[68,82,120]
        old=art.copy();old[70:90,100:120]=[50,62,91]
        ids=np.zeros_like(art);ids[70:90,100:120]=[13,224,176]
        got=sample(art,old,art,ids)
        self.assertEqual(got['outerTemple']['area'],400)
        self.assertEqual(got['outerTemple']['baseline']['brightFraction'],0)
        self.assertEqual(got['outerTemple']['candidate']['brightFraction'],1)
        self.assertIsNone(got['outerTemple']['baseline']['markHeightMmQ15_50_85'])
        self.assertIsNone(got['longFrontLock'])

    def test_unregistered_plate_refused(self):
        bad=np.zeros((500,492,3));self.assertRaises(ValueError,sample,bad,bad,bad,bad)
