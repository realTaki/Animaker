import unittest
import numpy as np
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import (projection_jacobian,pixel_ray,pixel_support,
    triangulate_track,residual_row)
from base.fit.rest_handles import fit_handle_system


GATES=dict(min_angle_deg=10,max_condition=30,max_rms_px=1,max_error_px=2)
def cams(distance=None):
    return [Camera([.02,.9,.01],.30,y,p,(390,520),distance) for y,p in [(-72,12),(-14,-8),(43,17),(110,0)]]

def track(p,cameras,sigma=.5):
    return [{'view_id':str(i),'camera':c,'visibility':'visible','xy':c(np.array([p]))[0,:2],'sigma_px':sigma}
            for i,c in enumerate(cameras)]

class Measurements(unittest.TestCase):
    def test_projection_and_rays_agree_with_renderer(self):
        P=np.array([[.01,.88,.04],[-.04,.94,.01],[.05,.92,-.04]])
        for D in (None,.7):
            for c in cams(D):
                q,J,near=projection_jacobian(c,P)
                np.testing.assert_allclose(np.c_[q,near],c(P),atol=1e-12)
                o,d=pixel_ray(c,q)
                np.testing.assert_allclose(np.cross(P-o,d),0,atol=1e-14)
                np.testing.assert_allclose(np.linalg.norm(d,axis=1),1,atol=1e-14)
                if D:self.assertTrue(np.all(np.sum((P-o)*d,axis=1)>0))
                for k in range(3):
                    v=np.eye(3)[k]*1e-7
                    fd=(c(P+v)[:,:2]-c(P-v)[:,:2])/2e-7
                    np.testing.assert_allclose(J[:,:,k],fd,atol=1e-6,rtol=1e-7)
                qs,js,ns=projection_jacobian(c,P[0])
                np.testing.assert_array_equal(qs,q[0]);np.testing.assert_array_equal(js,J[0]);self.assertAlmostEqual(ns,near[0])
    def test_exact_mixed_absolute_track(self):
        p=np.array([-.04,.94,.022]);cc=cams(.6)+cams(None)
        rec=triangulate_track(track(p,cc),**GATES)
        self.assertEqual(rec['status'],'accepted')
        np.testing.assert_allclose(rec['xyz'],p,atol=1e-12)
        self.assertEqual(rec['data_rank'],3);self.assertLess(rec['max_error_px'],1e-9)
        C=np.array(rec['nominal_covariance_world2'])
        self.assertTrue(np.all(np.linalg.eigvalsh(C)>0))
        rr=triangulate_track(track(p,cc,1.0),**GATES)
        np.testing.assert_allclose(rr['nominal_covariance_world2'],4*C,rtol=1e-12)
    def test_occlusion_is_not_zero_or_a_vote(self):
        p=np.array([-.04,.94,.022]);ob=track(p,cams(.8))
        ob.extend([{'view_id':'hidden','visibility':'occluded'},{'view_id':'unknown','visibility':'unknown'}])
        r=triangulate_track(ob,**GATES);self.assertEqual(r['status'],'accepted');self.assertEqual(r['visible_count'],4)
        np.testing.assert_allclose(r['xyz'],p,atol=1e-12)
        self.assertNotIn('residual_xy_px',r['rows'][-1])
        r=triangulate_track([ob[0],ob[-1]],**GATES);self.assertEqual(r['reason'],'insufficient_visible_views');self.assertNotIn('xyz',r)
    def test_reject_opposite_and_near_parallel(self):
        p=np.array([.01,.93,.02])
        for y in (0,.001,180):
            cs=[Camera([0,.91,0],.30,q,0,(390,520)) for q in (0,y)]
            r=triangulate_track(track(p,cs),**GATES)
            self.assertEqual(r['reason'],'ray_geometry_unobservable');self.assertNotIn('xyz',r)
    def test_wrong_true_identity_residual_is_not_admitted(self):
        p=np.array([-.04,.94,.022]);ob=track(p,cams(.8))
        ob[-1]['xy']=ob[-1]['xy']+[20.,-12.]
        r=triangulate_track(ob,**GATES);self.assertEqual(r['reason'],'reprojection_gate');self.assertNotIn('xyz',r)
    def test_pixel_center_and_owner_support(self):
        m=np.array([[1,1,0],[0,1,1]],bool);own=np.array([[4,8,-1],[-1,4,4]])
        q=np.array([[.5,.5],[1.5,.5],[2.5,.5],[1.5,1.5],[3,2],[-.01,.5]])
        v,s=pixel_support(q,m,owner_map=own,expected_owner=4)
        self.assertEqual(v.tolist(),[True,False,False,True,False,False])
        self.assertEqual(s,['visible','owner_mismatch','unknown','visible','out_of_view','out_of_view'])
        self.assertRaises(ValueError,pixel_support,q,m,owner_map=own)
    def test_signed_rows_and_existing_solver(self):
        p=np.array([0,.91,0]);d=np.array([.003,-.002,.004]);I=np.eye(3)
        ob=[]
        for k,c in enumerate(cams()):
            xy=c((p+d)[None])[0,:2]
            n=np.array([1.,.3]) if k%2 else None
            r=residual_row(c,p,xy,I,visibility='visible',image_normal=n)
            ob.append(r)
            if n is not None:
                n/=np.linalg.norm(n);self.assertAlmostEqual(r['delta'][0],n@(xy-c(p[None])[0,:2]))
                np.testing.assert_allclose(r['jacobian']@d,r['delta'],atol=1e-10)
        dx=fit_handle_system(ob,lower=-np.full(3,.02),upper=np.full(3,.02))
        np.testing.assert_allclose(dx,d,atol=1e-10)
        self.assertIsNone(residual_row(c,p,None,None,visibility='ambiguous'))
    def test_invalid_camera_input_and_bad_visibility(self):
        c=cams(.7)[0]
        self.assertRaises(ValueError,projection_jacobian,c,[0.,np.nan,0])
        self.assertRaises(ValueError,projection_jacobian,c,c.target+c.axes[2]*.8)
        self.assertRaises(ValueError,pixel_ray,c,[np.inf,0])
        p=np.array([0,.91,0]);a=track(p,cams())
        a[-1]['view_id']=a[0]['view_id'];self.assertRaises(ValueError,triangulate_track,a,**GATES)
        a=track(p,cams());a[-1]['visibility']='maybe';self.assertRaises(ValueError,triangulate_track,a,**GATES)
        a=track(p,cams());a[-1]['sigma_px']=0;self.assertRaises(ValueError,triangulate_track,a,**GATES)
        self.assertRaises(ValueError,residual_row,c,p,[0,0],np.eye(3),visibility='visible',image_normal=[0,0])
        self.assertRaises(ValueError,residual_row,c,p,[0,0],np.eye(3),visibility='visible',confidence=1.1)
    def test_condition_gate_uses_data_not_prior(self):
        p=np.array([0,.91,0]);cc=[Camera([0,.91,0],.30,q,0,(390,520)) for q in (0,15)]
        r=triangulate_track(track(p,cc),min_angle_deg=5,max_condition=2,max_rms_px=1,max_error_px=2)
        self.assertEqual(r['reason'],'ray_geometry_unobservable');self.assertGreater(r['ray_condition'],2)
if __name__=='__main__':unittest.main()
