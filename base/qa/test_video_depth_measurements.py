"""Analytic API diagnostics only, not modeling evidence; real replay separate."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fit'))
from video_depth_measurements import (sample_flow, chain_visible_tracks,
    triangulate_ray_tracks, VisibleDepthSupport, adjacent_dis_pair)
from calibrated_measurements import projection_jacobian, pixel_ray

def cam(deg=0,distance=3.):
    a=np.radians(deg);c,s=np.cos(a),np.sin(a)
    return SimpleNamespace(axes=np.array([[c,0,-s],[0,1,0],[s,0,c]]),
        target=np.zeros(3),distance=distance,span=1.,size=(64,80))
def track(cams, pts, errors=None, valid=None):
    x=np.stack([projection_jacobian(c,pts)[0]for c in cams])
    if errors is not None:x=x+errors
    return {'view_ids':tuple(range(len(cams))),'xy':x,
        'valid':np.ones(x.shape[:2],bool)if valid is None else valid}

try:
    import cv2
    CV=True
except ImportError:
    CV=False


class FlowContract(unittest.TestCase):
    @unittest.skipUnless(CV,"optional OpenCV")
    def test_sample_centers_boundary_and_invalid(self):
        h,w=12,16;a,b=np.meshgrid(np.arange(w),np.arange(h))
        f=np.stack([a,b],-1).astype(np.float32)
        q=np.array([[3.5,4.5],[3.75,4.75],[15.5,11.5],[.49,1],[np.nan,2],[15.6,3]])
        out,ok=sample_flow(f,q,chunk=1)
        np.testing.assert_allclose(out[:3],[[3,4],[3.25,4.25],[15,11]],atol=1e-6)
        np.testing.assert_array_equal(ok,[True,True,True,False,False,False])
        self.assertTrue(np.isnan(out[3:]).all())
        with self.assertRaises(ValueError):sample_flow(f,q,chunk=32761)

    @unittest.skipUnless(CV,"optional OpenCV")
    def test_explicit_paths_sample_count_and_occlusion(self):
        S=(16,24)
        M={j:np.ones(S,bool) for j in range(5)}
        f={}
        for j in range(4):
            a=np.zeros(S+(2,),np.float32);a[...,0]=.5
            f[j,j+1]=a;f[j+1,j]=-a
        # One row becomes invisible at an intermediate forward step: never
        # resurrect later even when back inside the visible instance mask.
        M[3][7,6]=False
        t=chain_visible_tracks(2,np.array([[5.5,7.5],[8.5,3.5]]),
             [[3,4],[1,0]],f,M,approved_frames=set(range(5)),sample_hops=(2,))
        self.assertEqual(t['view_ids'],(2,4,0))
        self.assertEqual(t['valid'].sum(0).tolist(),[2,3])
        self.assertTrue(np.isnan(t['xy'][1,0]).all())
        np.testing.assert_allclose(t['xy'][1,1],[9.5,3.5])
        np.testing.assert_allclose(t['xy'][2,1],[7.5,3.5])
        self.assertEqual(len(t['hops']),4)

    def test_split_rejects_unapproved_and_missing_link(self):
        # Prohibited intermediate view, not only sampled view.
        class Forbidden(dict):
            def __getitem__(self,k):
                raise AssertionError("flow array must not be read on invalid roster")
        f=Forbidden({(0,1):None,(1,0):None,(1,2):None,(2,1):None})
        m={0:None,1:None,2:None}
        with self.assertRaisesRegex(ValueError,'unapproved'):
            chain_visible_tracks(0,[[3.5,3.5]],[[1,2]],f,m,approved_frames={0,2},sample_hops=(2,))
        with self.assertRaisesRegex(ValueError,'missing'):
            chain_visible_tracks(0,[[3.5,3.5]],[[1]],{},m,approved_frames={0,1},sample_hops=(1,))

    @unittest.skipUnless(CV,"optional OpenCV")
    def test_backward_inconsistency_persists(self):
        S=(12,12);a=np.zeros(S+(2,),np.float32);b=a.copy();b[...,0]=1.
        m={i:np.ones(S,bool)for i in range(3)}
        f={(0,1):a,(1,0):b,(1,2):a,(2,1):a}
        t=chain_visible_tracks(0,[[3.5,4.5]],[[1,2]],f,m,approved_frames={0,1,2},sample_hops=(1,2))
        self.assertEqual(t['valid'][:,0].tolist(),[True,False,False])
        self.assertTrue(np.isnan(t['xy'][1:]).all())
    
    @unittest.skipUnless(CV,"optional OpenCV")
    def test_adjacent_dis_validation(self):
        a=np.zeros((32,32,3),np.uint8)
        with self.assertRaises(ValueError):adjacent_dis_pair(a,a[:,:16])
        with self.assertRaises(ValueError):adjacent_dis_pair(a,a,color_order="unknown")
        with self.assertRaises(ValueError):adjacent_dis_pair(a,a,preset=4)


class TriangulationContract(unittest.TestCase):
    def test_batch_real_camera_math(self):
        cams=[cam(a)for a in [0,25,50,85]]
        X=np.array([[.12,-.03,.04],[-.06,.12,.02]])
        t=track(cams,X);r=triangulate_ray_tracks(t,dict(enumerate(cams)))
        self.assertTrue(r['accepted'].all());np.testing.assert_allclose(r['xyz'],X,atol=1e-11)
        self.assertEqual(r['ray_count'].tolist(),[4,4]);self.assertTrue(np.isfinite(r['nominal_xyz_sigma_m']).all())
        self.assertTrue((r['nominal_xyz_sigma_m']>0).all())
        self.assertLess(float(np.nanmax(r['per_ray_reprojection_px'])),1e-10)

    def test_opposed_collinear_not_angular_support(self):
        cams=[cam(0),cam(180)]
        t=track(cams,np.array([[0,0,0.]]));r=triangulate_ray_tracks(t,dict(enumerate(cams)),min_views=2)
        self.assertFalse(r['accepted'][0]);self.assertEqual(r['reason'][0],'insufficient_acute_angle')
        self.assertTrue(np.isnan(r['xyz']).all())

    def test_visibility_count_and_bad_residual(self):
        cams=[cam(a)for a in [0,25,50,85]]
        X=np.zeros((2,3));valid=np.ones((4,2),bool);valid[2:,0]=False
        err=np.zeros((4,2,2));err[2,1,1]=4.
        t=track(cams,X,err,valid);r=triangulate_ray_tracks(t,dict(enumerate(cams)),max_mean_error_px=.3)
        self.assertEqual(r['reason'].tolist(),['insufficient_visible_views','mean_reprojection'])
        self.assertTrue(np.isnan(r['xyz']).all());self.assertTrue(np.isfinite(r['per_ray_reprojection_px'][:,1]).all())

    def test_orthographic_and_max_reprojection(self):
        cams=[cam(a,None)for a in [0,30,60,90]]
        X=np.array([[.05,0,.12]]);err=np.zeros((4,1,2));err[0,0,1]=.6
        t=track(cams,X,err)
        r=triangulate_ray_tracks(t,dict(enumerate(cams)),max_mean_error_px=1.,max_error_px=.3)
        self.assertEqual(r['reason'][0],'max_reprojection')
        self.assertTrue(np.isnan(r['xyz']).all())
        with self.assertRaises(ValueError):triangulate_ray_tracks(t,dict(enumerate(cams)),pixel_sigma_px=1e-300)


class LiftContract(unittest.TestCase):
    def test_raw_lift_and_explicit_missing(self):
        c=cam();q=np.array([[40.,32.],[20,20]])
        o,d=pixel_ray(c,np.array([40.,32.]))
        P=o+d*np.array([2.9,2.901,2.902,2.905,2.92,2.99,3.1])[:,None]
        f=np.array([1,1,2,2,2,9,9]);z=VisibleDepthSupport(P,f,c,allowed_source_frames={1,2})
        r=z.query(q,min_source_frames=2)
        self.assertEqual(r['raw_count'].tolist(),[5,0])
        self.assertEqual(r['foreground_count'].tolist(),[4,0])
        self.assertEqual(r['foreground_source_frames'].tolist(),[2,0])
        self.assertEqual(r['accepted'].tolist(),[True,False])
        self.assertAlmostEqual(r['camera_axis_depth_m'][0],2.9015,places=10)
        self.assertTrue(np.isnan(r['xyz'][1]).all())
        r=z.query(q,min_source_frames=3)
        self.assertEqual(r['reason'][0],'insufficient_source_frames')
        self.assertTrue(np.isnan(r['xyz']).all())
        r=z.query(q,depth_interval_m=[2.899,2.903])
        self.assertEqual(r['eligible_count'][0],3);self.assertEqual(r['reason'][0],'insufficient_interval_points')

    def test_orthographic_and_unqualified_visibility(self):
        c=cam(distance=None)
        z=VisibleDepthSupport(np.array([[0,0,.10],[0,0,.11]]),[4,5],c,allowed_source_frames={4,5})
        q=np.array([[40.,32.],[40.,32.]])
        r=z.query(q,min_points=2,visible=np.array([True,False]))
        self.assertEqual(r['accepted'].tolist(),[True,False])
        self.assertAlmostEqual(r['camera_axis_depth_m'][0],-.105,places=10)
        self.assertAlmostEqual(r['xyz'][0,2],.105,places=10)
        self.assertEqual(r['reason'][1],'unqualified_visibility')

    def test_empty_and_spread_guards(self):
        c=cam()
        z=VisibleDepthSupport(np.empty((0,3)),np.empty(0,int),c,allowed_source_frames={0})
        r=z.query([[40.,32.]])
        self.assertEqual(r['reason'][0],'insufficient_local_points')
        self.assertTrue(np.isnan(r['xyz']).all())
        o,d=pixel_ray(c,[40.,32.])
        z=VisibleDepthSupport(o+d*np.array([2.9,2.902,2.91,2.911,2.912])[:,None],[1,1,2,2,3],c,allowed_source_frames={1,2,3})
        r=z.query([[40.,32.]],max_front_spread_m=.001)
        self.assertEqual(r['reason'][0],'excess_foreground_spread')


if __name__ == '__main__':
    unittest.main()
