import unittest
import numpy as np
from .score_authored_fringe import first_skin,score

class AuthoredFringe(unittest.TestCase):
    def test_local_displacement_and_missing_evidence(self):
        def mask(y):
            s=np.zeros((290,90,3),np.int16)
            s[y:270,14:62]=[224,187,173]
            return s
        before,after,source=map(mask,[211,220,224])
        ids=np.zeros_like(before);ids[180:211,15:61]=[round(255*4/8),51,0]
        r=score(source,before,after,ids)
        self.assertEqual(set(r),{4})
        self.assertEqual(r[4]['rangePx'],[15,60])
        self.assertEqual((r[4]['beforeMAEPx'],r[4]['afterMAEPx']),(13.,4.))
        self.assertTrue(np.isnan(first_skin(source)[0]))
        with self.assertRaises(ValueError):score(source,before[:,10:],after,ids)
