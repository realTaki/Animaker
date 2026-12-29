"""Analytic API diagnostics only; actual native role parity is a separate script."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fit'))
from native_rim_profile import (PolarRing,RadialHermiteProfile,adaptive_ring_plan,
    realize_profile,phase_zipper,interpolate_ring_values,section_metrics,
    meridian_diagnostics,profile_mesh_rays)

def ring(n,y,r=1.,start=0,center=(0.,0.),slope=0.):
    u=np.arange(n)*2*np.pi/n-np.pi
    d=np.c_[np.sin(u),np.cos(u)]
    p=np.c_[center[0]+r*d[:,0],np.full(n,y),center[1]+r*d[:,1]]
    normal=np.c_[d[:,0],np.full(n,-slope),d[:,1]]
    return np.roll(p,start,axis=0),np.roll(normal,start,axis=0)

def profile(n=8,m=8,ys=(0.,2.),rs=(1.,1.),slopes=(0.,0.)):
    a,na=ring(n,ys[0],rs[0],3,slope=slopes[0])
    b,nb=ring(m,ys[1],rs[1],2,slope=slopes[1])
    return RadialHermiteProfile(PolarRing(a,na,[0,0]),PolarRing(b,nb,[0,0]),
        min_radius=.01,min_radial_normal_dot=.2,max_abs_radial_slope=2.)

class NativeProfileTests(unittest.TestCase):
    def test_cyclic_origin_and_real_edge(self):
        p,n=ring(4,0.,start=2);r=PolarRing(p,n,[0,0])
        self.assertTrue(np.allclose(r.phase,[0.,.25,.5,.75]))
        x=r.sample([.125],np.arange(4)[:,None]);self.assertAlmostEqual(x.radius[0],2**-.5)
        self.assertTrue(np.allclose(x.points[0,[0,2]],[-.5,-.5]))
        # Scalar channels use original input order, interpolation along actual edge.
        self.assertAlmostEqual(x.values[0,0],(r.order[0]+r.order[1])/2)

    def test_wrong_orientation_and_duplicates_fail(self):
        p,n=ring(8,0)
        cases=[(p[::-1],n[::-1],[0,0]),(np.vstack([p,p[0]]),np.vstack([n,n[0]]),[0,0]),
               (p,n,[3,0]),(p,np.zeros_like(n),[0,0])]
        for a,b,o in cases:
            with self.subTest(a=a.shape):
                with self.assertRaises(ValueError):PolarRing(a,b,o)

    def test_bad_phase_and_attributes(self):
        p,n=ring(8,0);r=PolarRing(p,n,[0,0])
        for u in [[1],[-.1],[np.nan]]:
            with self.assertRaises(ValueError):r.sample(u)
        with self.assertRaises(ValueError):r.sample([.2],[[3]])
        v=np.arange(8,dtype=np.uint8)[:,None]
        self.assertTrue(r.sample([.9375],v).values[0,0]<7.5)

    def test_cylinder_meridian_and_section(self):
        p=profile();u=p.lower.phase;x,v,a=p.evaluate(u,[0.,.5,1.],second=True)
        self.assertTrue(np.allclose(x[:,:,1],[np.full(8,0),np.full(8,1),np.full(8,2)]))
        self.assertTrue(np.allclose(v,[0,2,0]));self.assertTrue(np.allclose(a,0))
        q=section_metrics(p,u,[0,.5,1])
        self.assertTrue(all(np.allclose(r["width_depth"],[2,2])for r in q))
        self.assertTrue(all(np.allclose(r["bbox_center_xz"],[0,0])for r in q))
        md=meridian_diagnostics(p,u,[0,.5,1])
        self.assertTrue(np.allclose(md["curvature"],0));self.assertIsNone(md["minimum_radius"])

    def test_nonplanar_rim_value_and_derivative(self):
        a,na=ring(8,.1,1.,slope=.1);b,nb=ring(8,1.5,1.3,slope=.3)
        a[:,1]+=.05*a[:,0];b[:,1]+=.03*b[:,2]
        p=RadialHermiteProfile(PolarRing(a,na,[0,0]),PolarRing(b,nb,[0,0]),min_radius=.01,min_radial_normal_dot=.3,max_abs_radial_slope=1.)
        S=p.support;L,U,r0,r1,d,dy,m0,m1=p.parameters(S);q,v=p.evaluate(S,[0,1],True)
        self.assertTrue(np.allclose(q[0],L));self.assertTrue(np.allclose(q[1],U))
        self.assertTrue(np.allclose(v[0][:,[0,2]],dy[:,None]*m0[:,None]*d))
        self.assertTrue(np.allclose(v[1][:,[0,2]],dy[:,None]*m1[:,None]*d))

    def test_invalid_profile(self):
        p,n=ring(8,0);q,m=ring(8,1)
        for lo,hi in ((PolarRing(q,m,[0,0]),PolarRing(p,n,[0,0])),
                      (PolarRing(p,-n,[0,0]),PolarRing(q,m,[0,0])),
                      (PolarRing(p,n,[0,0]),PolarRing(q,m,[.1,0]))):
            with self.assertRaises(ValueError):RadialHermiteProfile(lo,hi,min_radius=.01,min_radial_normal_dot=.2,max_abs_radial_slope=1.)

    def test_adaptive_endpoints_and_unequal_zipper(self):
        p=profile(8,12);plan=adaptive_ring_plan(p,max_arc=.6,max_chord_error=.05,max_turn_deg=15,min_axial_gap=.01)
        self.assertTrue(np.array_equal(plan.phases[0],p.lower.phase))
        self.assertTrue(np.array_equal(plan.phases[-1],p.upper.phase))
        P,F,off=realize_profile(p,plan)
        self.assertTrue(np.array_equal(P[:8],p.lower.points))
        self.assertTrue(np.array_equal(P[-12:],p.upper.points))
        self.assertEqual(len(F),sum(len(a)+len(b)for a,b in zip(plan.phases[:-1],plan.phases[1:])))
        # Two physical open loop boundaries; every other edge incidence2.
        e,n=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0,return_counts=True)
        self.assertEqual(int((n==1).sum()),20);self.assertTrue(np.all(n<=2))
        g=phase_zipper(p.lower.phase,p.upper.phase);self.assertEqual(len(g),20);self.assertEqual(g.max(),19)
        with self.assertRaises(ValueError):phase_zipper(p.lower.phase,p.upper.phase,0,1)

    def test_intermediate_cubic_overshoot(self):
        with self.assertRaisesRegex(ValueError,"radial cubic"):
            profile(8,8,ys=(0.,10.),slopes=(-1.,1.))

    def test_sampling_abstains(self):
        p=profile()
        with self.assertRaises(ValueError):adaptive_ring_plan(p,max_arc=.01,max_chord_error=.001,max_turn_deg=1,min_axial_gap=.99)
        with self.assertRaises(ValueError):adaptive_ring_plan(p,max_arc=.01,max_chord_error=.001,max_turn_deg=1,min_axial_gap=0.)

    def test_endpoint_channel_copy(self):
        p=profile(8,12);plan=adaptive_ring_plan(p,max_arc=.5,max_chord_error=.05,max_turn_deg=15,min_axial_gap=.01)
        a=np.c_[np.arange(8),np.ones(8)];b=np.c_[np.arange(12),np.ones(12)]
        q=interpolate_ring_values(p,plan,a,b)
        self.assertTrue(np.array_equal(q[:8],a[p.lower.order]))
        self.assertTrue(np.array_equal(q[-12:],b[p.upper.order]))
        self.assertTrue(np.allclose(q[:,1],1))
        with self.assertRaises(ValueError):interpolate_ring_values(p,plan,a,b[:3])

    def test_actual_mesh_ray_diagnostic_api(self):
        p=profile();plan=adaptive_ring_plan(p,max_arc=.6,max_chord_error=.01,max_turn_deg=10,min_axial_gap=.01)
        P,F,_=realize_profile(p,plan)
        d=profile_mesh_rays(p,P,F,p.lower.phase,[.2,.4,.6,.8],merge_distance=1e-8,det_epsilon=1e-12)
        self.assertEqual(d["single_hit_count"],32);self.assertEqual(d["miss_count"],0)
        self.assertLessEqual(d["error_mean_p50_p95_max"][-1],1e-10)
        doubleP=np.vstack((P,P*.8));doubleF=np.vstack((F,F+len(P)))
        x=profile_mesh_rays(p,doubleP,doubleF,p.lower.phase,[.25,.5,.75],merge_distance=1e-8,det_epsilon=1e-12)
        self.assertEqual(x["multiple_hit_count"],24);self.assertIsNone(x["error_mean_p50_p95_max"])

if __name__=="__main__":unittest.main()
