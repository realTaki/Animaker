import unittest
import numpy as np
from .measure_upper_lock import STATIONS,visible,authored
class UpperLock(unittest.TestCase):
    def test_occluded_rows_are_not_invented(self):
        m=np.zeros((502,492),bool)
        for y in STATIONS:
            if y!=90:m[y,302:324]=True
        rows=visible(m)
        self.assertEqual(rows[0],[302,323]);self.assertIsNone(rows[2]);self.assertEqual(rows[3],[302,323])
    def test_trace_does_not_jump_to_remote_island(self):
        m=np.zeros((502,492),bool);m[STATIONS,300:325]=True;m[STATIONS[1:],250:276]=True
        self.assertTrue(all(r==[300,324] for r in visible(m)))
    def test_reject_incompatible_scale(self):
        with self.assertRaises(ValueError):visible(np.zeros((30,32),bool))
        with self.assertRaises(ValueError):authored(np.zeros((502,490,3),np.uint8),26)
