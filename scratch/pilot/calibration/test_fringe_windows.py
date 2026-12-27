import unittest
import numpy as np
from reference.pilot.calibration.score_fringe_windows import support,score
class Window(unittest.TestCase):
    def test_fixed_support_is_not_clipped_to_the_candidate_or_source(self):
        s=np.zeros((140,35,3),dtype=np.int16);s[77:128,3:8,:2]=[32,51];s[77:128,22:28,:2]=[223,51]
        mask=support(s);self.assertEqual(int(mask.sum()),51*25)
        old=np.zeros_like(s);new=old.copy();new[85:105,10:18]=[241,191,160]
        a=score(new,old,new,s)
        self.assertGreater(a['before']['missing'],0);self.assertEqual(a['after']['exclusiveOr'],0)
        new[80:118,30:]=[255,190,140]
        b=score(old,old,new,s);self.assertEqual(b['after']['extra'],a['before']['missing'])
    def test_unobserved_is_not_a_pass(self):
        with self.assertRaises(ValueError):support(np.zeros((140,35,3),dtype=np.int16))
