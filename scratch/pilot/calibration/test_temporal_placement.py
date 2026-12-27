"""Synthetic observations for the Pilot-specific visible profile protocol."""
import unittest
import numpy as np
from .score_temporal_placement import trace,compare_lock_curves,posterior_window_rows,compare_posterior_windows

class ProfileMeasurement(unittest.TestCase):
    @staticmethod
    def plate(dx=0):
        a=np.zeros((251,246,3),dtype=np.uint8)
        skin=(240,191,170)
        a[148:172,29:88]=skin
        a[128:149,122+dx:157+dx]=skin
        a[119:132,57:65]=(60,123,210)
        return a
    def test_fore_and_aft_motion_but_same_eye(self):
        u,v=(trace(self.plate(dx)) for dx in (0,8))
        self.assertEqual((u['noseToEarFront'], u['noseToEarBack']), (93,128))
        self.assertEqual((v['noseToEarFront'], v['noseToEarBack']), (101,136))
        self.assertEqual(u['noseToIris'],v['noseToIris'])
        self.assertEqual(len(u['rows']),11)
    def test_absent_evidence_is_not_a_zero(self):
        for s in [(slice(118,133),slice(56,66)),(slice(128,149),slice(121,158)),(slice(148,172),slice(29,88))]:
            with self.subTest(roi=s):
                a=self.plate();a[s]=0
                with self.assertRaises(ValueError):trace(a)

    def test_hidden_neck_rows_are_not_invented(self):
        a=np.zeros((251,246,3),dtype=np.uint8)
        a[125:206,112:131]=(235,195,172)
        base=posterior_window_rows(a,20)
        a[171:202,131:136]=(235,195,172)
        a[177:181]=0
        after=posterior_window_rows(a,20)
        self.assertEqual(len(base)-len(after),4)
        result=compare_posterior_windows(base,after)
        self.assertEqual(result['neck']['commonRows'],27)
        self.assertEqual(result['neck']['backEdgeMAEPx'],5.)
        self.assertEqual(result['neck']['frontEdgeMAEPx'],0.)
        self.assertEqual(result['upperEar']['backEdgeMAEPx'],0.)
        # Two separate supported islands in one row cannot identify one edge.
        a[155]=0
        a[155,102:114]=(240,200,180)
        a[155,125:138]=(240,200,180)
        self.assertNotIn(155,[r[0] for r in posterior_window_rows(a,20)])
        with self.assertRaises(ValueError):
            compare_posterior_windows(base,[r for r in after if r[0]<171])

    def test_partial_curve_never_fills_hidden_rows(self):
        a=[[y,41,60] for y in range(130,156)]
        b=[[y,43,59] for y in range(137,168)]
        v=compare_lock_curves(a,b)
        self.assertEqual((v['commonRows'],v['yRange'],v['frontEdgeMAEPx'],v['backEdgeMAEPx']),
                         (19,[137,155],2.,1.))
        with self.assertRaises(ValueError): compare_lock_curves(a,b+b[:1])
        with self.assertRaises(ValueError): compare_lock_curves(a,b[:3])
