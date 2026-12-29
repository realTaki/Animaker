"""Analytic API regression fixtures only; actual native replay separate."""
import unittest
import numpy as np
from base.fit.known_centerline_rail_match import (
    normalized_measured_arc,
    resample_observed_rail,
    finite_local_plane_roots,
    match_known_centerline_rails,
)


def fixture():
    t=np.linspace(0,1,25);C=np.column_stack([t,t*0,t*0])
    s=np.linspace(0,1,1001)
    rails=np.stack([np.column_stack([s,np.full_like(s,y),s*0])for y in (-.01,.01)])
    return C,t,rails


class KnownRailTests(unittest.TestCase):
    def test_actual_math_straight_fixture_and_original_anchors(self):
        C,t,rails=fixture()
        orig=(C.copy(),t.copy(),rails.copy());q=match_known_centerline_rails(C,t,rails)
        A,B=q['A'],q['B'];self.assertEqual(len(B['rows']),21);self.assertTrue(B['valid'].all())
        np.testing.assert_array_equal(A['rows'],np.arange(2,23));np.testing.assert_allclose(B['xyz'],A['xyz'],atol=1e-14,rtol=0)
        np.testing.assert_array_equal(B['endpoints'],rails[:,[0,-1]].transpose(1,0,2))
        self.assertEqual(q['post_order_guard_valid_count'],21)
        self.assertTrue(q['support']['joint_monotonic_order_supported'])
        self.assertFalse(q['original_observation_qualification']['passed'])  # no measurable arc mismatch
        for a,b in zip((C,t,rails),orig):np.testing.assert_array_equal(a,b)

    def test_arclength_resampling_uses_measured_polyline(self):
        p=np.array([[0.,0,0],[.25,0,0],[1,0,0]],'float64');t,L=normalized_measured_arc(p)
        np.testing.assert_array_equal(t,[0,.25,1]);self.assertEqual(L,1.)
        z,L=resample_observed_rail(p);np.testing.assert_allclose(z[:,0],np.linspace(0,1,1001),rtol=0,atol=1e-15)
        np.testing.assert_array_equal(z[[0,-1]],p[[0,-1]])

    def test_finite_segment_root(self):
        s=np.linspace(0,1,1001);r,n,f=finite_local_plane_roots(s-.4732,.5)
        self.assertEqual(n,1);self.assertFalse(f);np.testing.assert_allclose(r,[.4732],atol=1e-14,rtol=0)

    def test_exact_zero_vertex_once(self):
        s=np.linspace(0,1,1001);r,n,f=finite_local_plane_roots(s-.5,.5)
        self.assertEqual(n,1);self.assertFalse(f);np.testing.assert_array_equal(r,[.5])

    def test_local_flat_ambiguity(self):
        s=np.linspace(0,1,1001);d=s-.5;d[499:502]=0.
        r,n,f=finite_local_plane_roots(d,.5);self.assertTrue(f);self.assertEqual(n,3)

    def test_local_window_no_alternate_outside(self):
        s=np.linspace(0,1,1001);r,n,f=finite_local_plane_roots(s-.1,.5)
        self.assertEqual(n,1);self.assertEqual(len(r),0);self.assertFalse(f)

    def test_global_multiple_roots_separate_from_local(self):
        s=np.linspace(0,1,1001);d=(s-.1)*(s-.5)*(s-.9)
        r,n,f=finite_local_plane_roots(d,.5)
        self.assertEqual(n,3);np.testing.assert_array_equal(r,[.5]);self.assertFalse(f)

    def test_multiple_roots_in_same_local_window(self):
        s=np.linspace(0,1,1001);d=(s-.45)*(s-.55)
        r,n,f=finite_local_plane_roots(d,.5)
        self.assertEqual(n,2);self.assertEqual(len(r),2);self.assertFalse(f)

    def test_missing_one_rail_keeps_both_coordinates_unknown(self):
        C,t,rails=fixture();rails[0,:,0]=.2+.6*rails[0,:,0]
        q=match_known_centerline_rails(C,t,rails);v=q['B']['valid']
        self.assertTrue(v.any());self.assertFalse(v.all())
        self.assertTrue(np.isnan(q['B']['s'][~v]).all());self.assertTrue(np.isnan(q['B']['xyz'][~v]).all())
        self.assertTrue(q['A']['valid'].all())

    def test_nonmonotonic_chart_abstains_everywhere(self):
        C,t,rails=fixture();rails[0,:,0]=1-rails[0,:,0]
        q=match_known_centerline_rails(C,t,rails)
        self.assertTrue(q['joint_unique_local_before_order_guard'].any());self.assertFalse(q['support']['joint_monotonic_order_supported'])
        self.assertFalse(q['B']['valid'].any());self.assertTrue(np.isnan(q['B']['xyz']).all())
        self.assertTrue(np.isnan(q['B']['s']).all())

    def test_no_joint_support_is_not_pass(self):
        C,t,rails=fixture();rails[0,:,0]+=2
        q=match_known_centerline_rails(C,t,rails)
        self.assertFalse(q['B']['valid'].any());self.assertEqual(q['post_order_guard_valid_count'],0)
        self.assertFalse(q['original_observation_qualification']['passed'])

    def reject(self,mutator):
        C,t,rails=fixture();C,t,rails=mutator(C,t,rails)
        with self.assertRaises(ValueError):match_known_centerline_rails(C,t,rails)

    def test_wrong_rail_sample_count(self):self.reject(lambda C,t,r:(C,t,r[:,:999]))
    def test_wrong_rail_number(self):self.reject(lambda C,t,r:(C,t,r[:1]))
    def test_wrong_point_dimension(self):self.reject(lambda C,t,r:(C[:,:2],t,r))
    def test_short_centerline(self):self.reject(lambda C,t,r:(C[:20],t[:20],r))
    def test_float32_input_no_implicit_cast(self):self.reject(lambda C,t,r:(C,t,r.astype('float32')))
    def test_nonfinite_rails(self):self.reject(lambda C,t,r:(C,t,r*np.nan))
    def test_bad_station_endpoint(self):self.reject(lambda C,t,r:(C,t*.99,r))
    def test_bad_station_order(self):self.reject(lambda C,t,r:(C,t[::-1],r))
    def test_non_measured_guide_arclength(self):self.reject(lambda C,t,r:(C,t*t,r))
    def test_duplicate_measured_centerline(self):self.reject(lambda C,t,r:(np.repeat(C[:1],len(C),axis=0),t,r))
    def test_duplicate_measured_rail(self):self.reject(lambda C,t,r:(C,t,np.repeat(r[:,:1],1001,axis=1)))
    def test_unqualified_numeric_extent(self):self.reject(lambda C,t,r:(C*1e200,t,r*1e200))
    def test_bad_plane_station(self):
        with self.assertRaises(ValueError):finite_local_plane_roots(np.linspace(-1,1,1001),1.1)
    def test_invalid_plane_samples(self):
        with self.assertRaises(ValueError):finite_local_plane_roots(np.linspace(-1,1,10),.5)
    def test_degenerate_rail_resampling(self):
        with self.assertRaises(ValueError):resample_observed_rail(np.zeros((2,3),'float64'))


if __name__=='__main__':unittest.main()
