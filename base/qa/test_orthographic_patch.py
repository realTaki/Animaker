"""Synthetic role-free, genuine 2D-to-3D parameter recovery fixtures."""
import unittest
import numpy as np
try:
    from base.fit.orthographic_patch import boundary_mesh,feature,fit_depth,intervals
except ModuleNotFoundError:
    from orthographic_patch import boundary_mesh,feature,fit_depth,intervals

def source_shape():
    # One connected concave mask, non-square canvas, no real artist/asset.
    m=np.zeros((96,128),bool)
    m[31:64,39:88]=True
    m[31:40,58:69]=False
    m[55:64,50:56]=False
    return m

def synth_view(m,a,z0,coef,origin,model='plane'):
    # Independent physical pixel-cell plane projection. Sample true mask
    # interval projected endpoints (not fitter's observations or GT labels).
    y,x=np.nonzero(m);center=np.array([(x.min()+x.max()+1)/2,(y.min()+y.max()+1)/2])-origin
    rad=np.array([(x.max()-x.min()+1)/2,(y.max()-y.min()+1)/2])
    q=np.zeros_like(m);outx=np.arange(m.shape[1])+.5
    aa=np.deg2rad(a)
    for y in range(m.shape[0]):
        for l,r in intervals(m[y]):
            # Plane monotone exact or smoothly curved range on row.
            xx=np.linspace(l,r,64);pp=np.c_[xx,np.full(len(xx),y+.5)]-origin
            z=z0+feature(pp,center,rad,model)@coef
            proj=origin[0]+pp[:,0]*np.cos(aa)-z*np.sin(aa)
            if proj[-1]<=proj[0]:continue
            q[y]|=(outx>=proj.min())&(outx<proj.max())
    return q

class OpticalPatch(unittest.TestCase):
    def setUp(self):
        self.m=source_shape();self.origin=np.array([61.,49.]);self.angles=[-60,-35,30,60]
        self.z0=18.;self.plane=np.array([8.,3.5,-2.])
        self.obs={a:synth_view(self.m,a,self.z0,self.plane,self.origin)for a in self.angles}

    def test_known_plane_observations_not_depth(self):
        d,r,c,h=fit_depth(self.m,self.obs,self.angles,'plane',self.z0,image_origin_px=self.origin)
        self.assertIsNotNone(d);self.assertEqual(r['rank'],3)
        np.testing.assert_allclose(d,self.plane,atol=.45,rtol=0)
        self.assertLess(r['unweightedFitBoundaryMAEPx'],.5)
        self.assertEqual(r['badMonotoneRows'],0)
        # True held yaw was not provided to fitter.
        a=18.;hold=synth_view(self.m,a,self.z0,self.plane,self.origin)
        q=synth_view(self.m,a,self.z0,d,self.origin)
        self.assertGreater(np.count_nonzero(hold&q)/np.count_nonzero(hold|q),.98)

    def test_known_quadratic_and_same_topology(self):
        coef=np.array([8.,2.,-1.,.9,.8,-.6])
        obs={a:synth_view(self.m,a,self.z0,coef,self.origin,'quadratic')for a in self.angles}
        d,r,c,rad=fit_depth(self.m,obs,self.angles,'quadratic',self.z0,image_origin_px=self.origin)
        self.assertIsNotNone(d);self.assertEqual(r['rank'],6)
        p,t,meta=boundary_mesh(self.m,image_origin_px=self.origin)
        z=self.z0+feature(p,c,rad,'quadratic')@d
        self.assertEqual(z.shape,(len(p),));self.assertTrue(np.isfinite(z).all())
        self.assertLess(r['unweightedFitBoundaryMAEPx'],.55)
        a=18.;ho=synth_view(self.m,a,self.z0,coef,self.origin,'quadratic');pr=synth_view(self.m,a,self.z0,d,self.origin,'quadratic')
        self.assertGreater(np.count_nonzero(ho&pr)/np.count_nonzero(ho|pr),.97)

    def test_concave_mesh_area_and_shared_edges(self):
        p,t,r=boundary_mesh(self.m,False,image_origin_px=self.origin);q,u,s=boundary_mesh(self.m,True,image_origin_px=self.origin)
        self.assertEqual(len(t),len(p)-2);self.assertEqual(len(u),4*len(t));np.testing.assert_array_equal(q[:len(p)],p)
        self.assertAlmostEqual(r['meshFrontAreaPx2'],s['meshFrontAreaPx2'],places=8)
        for a,b in [(p,t),(q,u)]:
            self.assertEqual(len(np.unique(b)),len(a));self.assertTrue(np.isfinite(a).all())
            e=np.sort(np.vstack((b[:,[0,1]],b[:,[1,2]],b[:,[2,0]])),axis=1);_,counts=np.unique(e,axis=0,return_counts=True)
            self.assertTrue(np.all(counts<=2));self.assertTrue(np.any(counts==1))

    def test_empty_target_is_underdetermined_not_shape(self):
        o={a:np.zeros_like(self.m)for a in self.angles}
        d,r,c,h=fit_depth(self.m,o,self.angles,'plane',self.z0)
        self.assertIsNone(d);self.assertIn('rejected',r);self.assertEqual(r['correspondences'],0)

    def test_malformed_masks_observations_and_parameters(self):
        bad_disconnected=self.m.copy();bad_disconnected[5:8,5:8]=True
        bad_hole=self.m.copy();bad_hole[45:48,70:73]=False
        bad_clipped=self.m.copy();bad_clipped[:,40]=True
        for x in [self.m.astype(np.uint8),bad_disconnected,bad_hole,bad_clipped,np.zeros_like(self.m)]:
            with self.subTest(kind='bad front'):
                with self.assertRaises(ValueError):boundary_mesh(x)
                with self.assertRaises(ValueError):fit_depth(x,self.obs,self.angles,'plane',self.z0)
        bad=[(self.obs,[-35,-35],'plane',0.),
             (self.obs,[float('nan'),30],'plane',0.),
             (self.obs,[0,30],'plane',0.),
             (self.obs,[180,30],'plane',0.),
             (self.obs,[-35,31],'plane',0.),
             ({-35:self.m,30:self.m[:,:-1]},[-35,30],'plane',0.),
             ({-35:self.m,30:self.m.astype(np.float64)},[-35,30],'plane',0.),
             ({-35:self.m,30:bad_clipped},[-35,30],'plane',0.),
             (self.obs,[-35,30],'invalid',0.),
             (self.obs,[-35,30],'plane',True),
             (self.obs,[-35,30],'plane',np.inf)]
        for o,a,k,z in bad:
            with self.subTest(angle=a,model=k):
                with self.assertRaises(ValueError):fit_depth(self.m,o,a,k,z)
        for value in [False,[1,np.nan],[1e20,0]]:
            with self.subTest(origin=value):
                with self.assertRaises(ValueError):boundary_mesh(self.m,image_origin_px=value)
        with self.assertRaises(ValueError):boundary_mesh(self.m,subdivide=1)
        with self.assertRaises(ValueError):boundary_mesh(self.m,tolerance_px=np.nan)
        with self.assertRaises(ValueError):feature(np.array([[1.,2.]]),[0,0],[0,1],'plane')
        with self.assertRaises(ValueError):feature(np.array([[np.inf,2.]]),[0,0],[1,1],'quadratic')

if __name__=='__main__':unittest.main()
