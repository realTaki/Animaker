"""Role-free synthetic thin strip: actual observation-only curve recovery."""
import unittest
import numpy as np
try:
    from base.fit.orthographic_patch import ribbon_mesh,fit_ribbon_depth,feature
except ModuleNotFoundError:
    from orthographic_patch import ribbon_mesh,fit_ribbon_depth,feature
try:
    from base.qa.test_orthographic_patch import synth_view
except ModuleNotFoundError:
    from test_orthographic_patch import synth_view

def ribbon():
    m=np.zeros((96,128),bool)
    # Analytic monotone footprint, gently arched centerline; known
    # independent layer, no external reference or artist asset.
    for x in range(32,96):
        t=(x+.5-64)/32
        y=int(round(32+12*t*t+2*t**3))
        w=2+int(abs(t)<.4)
        m[y:y+w,x]=True
    return m
class RibbonStudy(unittest.TestCase):
    def setUp(self):
        self.m=ribbon();self.origin=np.array([64.,48.]);self.angles=[-60,-35,35,60];self.z0=23.
        self.coeff=np.array([8.,7.,-2.,-3.,3.5])
        self.obs={a:synth_view(self.m,a,self.z0,self.coeff,self.origin,'ribbon-cubic')for a in self.angles}

    def test_curve_with_known_held(self):
        p,t,c,rad,receipt=ribbon_mesh(self.m,assume_continuous_component=True,image_origin_px=self.origin)
        self.assertEqual((len(p),len(t)),(34,32));self.assertEqual(receipt['unknownColumnIndices'],[])
        d,r,c1,rr=fit_ribbon_depth(self.m,self.obs,self.angles,'ribbon-cubic',self.z0,image_origin_px=self.origin,assume_continuous_component=True)
        pd,pr,_,_=fit_ribbon_depth(self.m,self.obs,self.angles,'plane',self.z0,image_origin_px=self.origin,assume_continuous_component=True)
        self.assertIsNotNone(d);self.assertIsNotNone(pd);self.assertEqual(r['rank'],5)
        np.testing.assert_array_equal(c,c1);np.testing.assert_array_equal(rad,rr)
        zz=self.z0+feature(p,c,rad,'ribbon-cubic')@d;true=self.z0+feature(p,c,rad,'ribbon-cubic')@self.coeff
        self.assertLess(np.mean(abs(zz-true)),.9)
        # Known truth only as evaluation: actual omitted camera.
        a=20.;g=synth_view(self.m,a,self.z0,self.coeff,self.origin,'ribbon-cubic')
        x=synth_view(self.m,a,self.z0,d,self.origin,'ribbon-cubic');y=synth_view(self.m,a,self.z0,pd,self.origin,'plane')
        iou=lambda a,b:np.count_nonzero(a&b)/np.count_nonzero(a|b)
        self.assertGreater(iou(g,x),.85);self.assertGreater(iou(g,x),iou(g,y))
        self.assertLess(r['unweightedFitBoundaryMAEPx'],pr['unweightedFitBoundaryMAEPx'])

    def test_explicit_fragment_hypothesis(self):
        m=self.m.copy();m[:,51:53]=False;old=m.copy()
        with self.assertRaises(ValueError):ribbon_mesh(m)
        p,t,c,r,receipt=ribbon_mesh(m,assume_continuous_component=True)
        np.testing.assert_array_equal(m,old);self.assertEqual(receipt['unknownColumnIndices'],[51,52]);self.assertEqual(receipt['maxUnknownGapColumns'],2)
        with self.assertRaises(ValueError):fit_ribbon_depth(m,self.obs,self.angles,'plane',self.z0)
        m[:,51:54]=False
        with self.assertRaises(ValueError):ribbon_mesh(m,assume_continuous_component=True)

    def test_reject_multiple_vertical_bands_and_bad_stations(self):
        m=self.m.copy();m[12,55]=True
        for value in [m,self.m.astype(float)]:
            with self.assertRaises(ValueError):ribbon_mesh(value,assume_continuous_component=True)
        for n in [True,3,300,5.5]:
            with self.assertRaises(ValueError):ribbon_mesh(self.m,stations=n,assume_continuous_component=True)
        with self.assertRaises(ValueError):fit_ribbon_depth(self.m,self.obs,self.angles,'quadratic',self.z0,assume_continuous_component=True)

if __name__=='__main__':unittest.main()
