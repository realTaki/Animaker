import unittest
import numpy as np
from base.fit.rest_handles import fit_handle_system,fit_handle

class SharedRestSystem(unittest.TestCase):
    def setUp(self):
        self.obs=[dict(jacobian=[[1,0],[0,1]],delta=[2.,3.]),
                  dict(jacobian=[[1,1]],delta=[5.])]
    def fit(self, obs=None, **kw):
        return fit_handle_system(self.obs if obs is None else obs,
            **dict(dict(lower=[-10.,-10.],upper=[10.,10.]),**kw))
    def test_mixed_contour_and_landmark(self):
        np.testing.assert_allclose(self.fit(),[2.,3.],atol=1e-6)
        f=self.fit(regularizer=[[.05,-.05],[.01,0],[0,.01]])
        np.testing.assert_allclose(f,[2.,3.],atol=.01)
    def test_confident_mixed_angles_and_bounds(self):
        f=self.fit(self.obs+[dict(jacobian=[[1.,0]],delta=[-100.],confidence=.0001)])
        np.testing.assert_allclose(f,[2.,3.],atol=.2)
        f=self.fit(upper=[1.,2.])
        np.testing.assert_allclose(f,[1.,2.],atol=1e-5)
    def test_rank_prior_not_data(self):
        with self.assertRaisesRegex(ValueError,"condition"):
            self.fit([dict(jacobian=[[1,0]],delta=[2.])],regularizer=[[0,100]])
        with self.assertRaisesRegex(ValueError,"condition"):
            self.fit([dict(jacobian=[[1,0]],delta=[1.]),dict(jacobian=[[1,1e-8]],delta=[1.])])
    def test_bad_arguments(self):
        for opts in [dict(lower=[-10]),dict(upper=[0,-1]),dict(lower=[0,0],upper=[0,0]),
                     dict(lower=[np.nan,-1]),dict(pixel_transition=0),dict(max_condition=np.inf),
                     dict(regularizer=[[1,0,3]]),dict(regularizer=[[1,np.nan]]),
                     dict(pixel_transition=[2]),dict(max_condition=True)]:
            with self.subTest(opts=opts),self.assertRaises(ValueError):
                self.fit(**opts)
        for ob in [None,{},dict(jacobian=[[1,0]],delta=[1],confidence=0),
                   dict(jacobian=[[1,0]],delta=[1],confidence=-1),
                   dict(jacobian=[[1,0]],delta=[1],confidence=1.1),
                   dict(jacobian=[[1,0]],delta=[1],confidence=[.1]),
                   dict(jacobian=[[1,0],[0,1],[1,1]],delta=[1,1,2]),
                   dict(jacobian=[[1,np.inf]],delta=[1]),dict(jacobian=[[1,0]],delta=[np.nan]),
                   dict(jacobian=[[1,0]],delta=[[1]]),dict(jacobian=[1,0],delta=[1]),
                   dict(jacobian=[["1",0]],delta=[1]),dict(jacobian=[[1,0]],delta=[1],confidence=True)]:
            with self.subTest(ob=ob),self.assertRaises(ValueError):
                self.fit([ob]+self.obs)
        with self.assertRaises(ValueError):self.fit([])
    def test_legacy_api(self):
        for u in (1.,1000.):
            target=np.array([3.,-2.,5.])*u
            rows=[]
            for a in [-55,0,40]:
                c,s=np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))
                j=np.array([[c,0,-s],[0,-1,0]])/u
                rows.append(dict(jacobian=j,delta=j@target))
            baseline=fit_handle(rows,max_displacement=9*u)
            actual=fit_handle_system(rows,lower=[-9*u]*3,upper=[9*u]*3)
            np.testing.assert_allclose(actual,baseline,atol=3e-5*u)
if __name__=="__main__":unittest.main()
