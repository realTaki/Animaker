import unittest
import numpy as np
from .score_temporal_wrap import ear_island,skin_extent

class VisibleTemporalWrap(unittest.TestCase):
    def setUp(self):
        self.blank=np.zeros((502,492,3),int)
    def test_windows_report_actual_aperture_not_hypothetical_completion(self):
        x=self.blank.copy(); x[240:262,375:384]=(240,187,169)
        self.assertEqual(ear_island(x,26),{'areaPx2':198,'bbox':[375,240,384,262]})
        x[240:262,:375]=(240,187,169)
        self.assertIsNone(ear_island(x,26))  # Continuous with face, no separate island.
    def test_ambiguous_two_islands_have_no_measurement(self):
        x=self.blank.copy()
        for s in [344,375]:x[240:262,s:s+6]=(240,187,169)
        self.assertIsNone(ear_island(x,0))
    def test_rows_only_include_supported_visible_face(self):
        x=self.blank.copy();x[310:329,145:270]=(241,200,181)
        r=skin_extent(x,26)
        self.assertEqual(set(r),set(range(310,329)))
        self.assertEqual(r[315].tolist(),[145,270])
