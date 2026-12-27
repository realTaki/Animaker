import unittest
import numpy as np
from base.fit.rest_handles import fit_handle

class RestHandles(unittest.TestCase):
    @staticmethod
    def views(point, units, camera_angles):
        views=[]
        for angle in camera_angles:
            c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
            J=np.array([[c,0,-s],[0,-1,0]])/units
            views.append({'jacobian':J,'delta':J@point})
        return views
    def test_physical_projection_at_two_author_scales(self):
        for u in [1.,1000.]:
            target=np.array([3.,-2.,5.])*u
            obs=self.views(target,u,[-55,0,40])
            q=fit_handle(obs,max_displacement=9*u)
            np.testing.assert_allclose(q,target,atol=2E-5*u)
    def test_reject_hidden_depth(self):
        with self.assertRaises(ValueError):
            fit_handle(self.views(np.ones(3),1,[0,0]),max_displacement=10)
    def test_near_parallel_ill_conditioned_even_with_ridge(self):
        views=[dict(jacobian=[[1,0,0],[0,1,0]],delta=[1,1]), dict(jacobian=[[1,0,1e-6],[0,1,0]],delta=[1.1,1])]
        with self.assertRaisesRegex(ValueError,'condition'):fit_handle(views,max_displacement=1e3,ridge=.001)
        for opts in [dict(max_displacement=np.inf),dict(max_displacement=10,max_condition=np.nan)]:
            with self.assertRaises(ValueError):fit_handle(views,**opts)
    def test_occlusion_and_uncertain_matches(self):
        target=np.array([-1.,1.,4.])
        o=self.views(target,1,[-65,-35,20,55]);bad=o[-1]
        bad['delta']=bad['delta']+[20,15];bad['confidence']=.01
        r=fit_handle(o,max_displacement=7,ridge=.02)
        self.assertLess(np.linalg.norm(r-target),.7)
