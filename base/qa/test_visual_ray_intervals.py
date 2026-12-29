"""Analytic API/degeneracy unit checks, not a synthetic reconstruction result."""
import unittest
import numpy as np
from base.qa.render_views import Camera
from base.fit.visual_ray_intervals import positive_ray_box, visual_ray_intervals

class RayIntervals(unittest.TestCase):
    def test_box(self):
        self.assertEqual(positive_ray_box([0,0,2],[0,0,-1],[-1,-1,-.1],[1,1,.1]),(1.9,2.1))
        self.assertIsNone(positive_ray_box([2,0,2],[0,0,-1],[-1,-1,-.1],[1,1,.1]))
        self.assertIsNone(positive_ray_box([0,0,2],[0,0,1],[-1,-1,-.1],[1,1,.1]))
        with self.assertRaises(ValueError):positive_ray_box([0,0,2],[0,0,-2],[-1,-1,-.1],[1,1,.1])
    def setUp(self):
        self.cam=Camera([0,0,0],1,0,0,(80,80),2)
        self.mask=np.ones((80,80),bool)
    def call(self, views=None,**kw):
        options=dict(step_m=.01,tolerance_px=0,max_narrow_width_m=.03)
        options.update(kw)
        return visual_ray_intervals(self.cam,[[40,40]],[-.1,-.1,-.0101],[.1,.1,.0101],
                                    [(self.cam,self.mask)] if views is None else views,**options)
    def test_interval_not_depth(self):
        a=self.call();q=a["rows"][0]
        np.testing.assert_allclose(q["feasible_intervals"],[[1.99,2.01,3]],atol=1e-12)
        self.assertTrue(q["interval_qualified"]);self.assertNotIn("depth",q)
        self.assertEqual(q["status"],"narrow_feasible_interval")
    def test_broad_unknown(self):
        q=self.call(max_narrow_width_m=.001)["rows"][0]
        self.assertFalse(q["interval_qualified"]);self.assertEqual(q["status"],"broad_support")
    def test_disjoint(self):
        # Two separated raster bands in a side-view silhouette reject a depth choice.
        side=Camera([0,0,0],.2,90,0,(100,100),2)
        m=np.zeros((100,100),bool);m[:,14:26]=True;m[:,74:86]=True
        r=visual_ray_intervals(self.cam,[[40,40]],[-.1,-.1,-.08],[.1,.1,.08],
                               [(side,m)],step_m=.001,tolerance_px=0,max_narrow_width_m=.2)["rows"][0]
        self.assertGreater(len(r["feasible_intervals"]),1);self.assertFalse(r["interval_qualified"])
    def test_invalid(self):
        for kw in (dict(step_m=0),dict(step_m=1e-100),dict(tolerance_px=-1),
                   dict(max_samples=1),dict(max_narrow_width_m=float("nan")),dict(step_m="0.01"),dict(tolerance_px=True)):
            with self.assertRaises(ValueError):self.call(**kw)
        with self.assertRaises(ValueError):
            visual_ray_intervals(self.cam,[[81,40]],[-.1,-.1,-.01],[.1,.1,.01],
                [(self.cam,self.mask)],step_m=.01,tolerance_px=0,max_narrow_width_m=.03)
        with self.assertRaises(ValueError):self.call(views=[])
        with self.assertRaises(ValueError):self.call(views=[(self.cam,self.mask.astype(float))])
        with self.assertRaises(ValueError):self.call(views=[(self.cam,np.zeros_like(self.mask))])
        with self.assertRaises(ValueError):
            visual_ray_intervals(Camera([0,0,0],1,size=(80,80)),[[40,40]],[-.1,-.1,-.0101],[.1,.1,.0101],
                                 [(self.cam,self.mask)],step_m=.01,tolerance_px=0,max_narrow_width_m=.03)
