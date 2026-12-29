"""Analytic API guards only; genuine native exact replay is separate."""
import unittest
import numpy as np
from strict_crossing_gate import candidates,exact
from radius_bucket_contacts import radius_bucket_candidates,radius_bucket_candidates_with_receipt,radius_bucket_exact


def fixture():
    # Independent indexed triangles of mixed radii; intentional coincident
    # POSITION with distinct original raw IDs and true shared raw adjacency.
    p=np.array([[0,0,0],[2,0,0],[0,2,0],[0,0,0],[.1,.1,-1],[.6,.4,1],
                [0,.11,-.03],[.16,.11,.03],[.05,.16,.03],
                [3,3,3],[3.001,3,3],[3,3.001,3]],dtype='<f8')
    f=np.array([[0,1,2],[3,4,5],[0,7,8],[6,7,8],[9,10,11]],dtype=np.int64)
    ch=np.array([True,True,False,True,False])
    return p,f,ch


class RadiusBucketTests(unittest.TestCase):
    def test_exact_mixed_radius_candidate_and_strict_parity(self):
        p,f,ch=fixture();p0=p.copy();f0=f.copy();c0=ch.copy()
        a=candidates(p,f,ch);b,r=radius_bucket_candidates_with_receipt(p,f,ch)
        self.assertEqual(a.tobytes(),b.tobytes());self.assertEqual(exact(p,f,ch).tobytes(),radius_bucket_exact(p,f,ch).tobytes())
        self.assertEqual(sum(r['classSizes']),len(f));self.assertEqual(r['conservativePairCount'],len(a))
        self.assertGreater(r['nonemptyTrees'],1);np.testing.assert_array_equal(p,p0);np.testing.assert_array_equal(f,f0);np.testing.assert_array_equal(ch,c0)

    def test_original_raw_index_exclusion_not_position_weld(self):
        p,f,ch=fixture();a=radius_bucket_candidates(p,f,ch)
        pairs=set(map(tuple,a))
        self.assertIn((0,1),pairs)  # equal position but distinct original raw IDs
        self.assertNotIn((0,2),pairs)  # original raw vertex 0 shared
        self.assertNotIn((2,3),pairs)  # original raw vertices 7, 8 shared
        self.assertEqual(a.tobytes(),candidates(p,f,ch).tobytes())

    def test_same_face_never_reported(self):
        p,f,ch=fixture();a=radius_bucket_candidates(p,f,np.ones(len(f),bool))
        self.assertTrue(np.all(a[:,0]<a[:,1]));self.assertEqual(list(map(tuple,a)),sorted(set(map(tuple,a))))

    def test_sparse_selection_preserves_original_ids(self):
        p,f,ch=fixture();ch[:]=False;ch[1]=True
        a=radius_bucket_candidates(p,f,ch)
        self.assertEqual(a.tobytes(),candidates(p,f,ch).tobytes())
        self.assertTrue(np.all((a==1).any(1)))

    def test_nonempty_region_no_candidates(self):
        p,f,ch=fixture();ch[:]=False;ch[4]=True
        a=radius_bucket_candidates(p,f,ch)
        self.assertEqual(a.shape,(0,2));self.assertEqual(radius_bucket_exact(p,f,ch).shape,(0,2))

    def test_zero_radius_single_triangle_allowed_with_other_support(self):
        p=np.array([[0.,0,0],[0,0,0],[0,0,0],[-1,-1,0],[1,-1,0],[0,1,0]],dtype='float64')
        f=np.array([[0,1,2],[3,4,5]],dtype='int64');ch=np.ones(2,bool)
        self.assertEqual(radius_bucket_candidates(p,f,ch).tobytes(),candidates(p,f,ch).tobytes())

    def test_closed_aabb_boundary_kept_same(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,0,0],[2,0,0],[1,1,0]],dtype='float64')
        f=np.array([[0,1,2],[3,4,5]]);ch=np.ones(2,bool)
        self.assertEqual(radius_bucket_candidates(p,f,ch).tobytes(),candidates(p,f,ch).tobytes())

    def reject(self,func):
        p,f,ch=fixture();p,f,ch=func(p,f,ch)
        with self.assertRaises(ValueError):radius_bucket_candidates(p,f,ch)
        with self.assertRaises(ValueError):radius_bucket_exact(p,f,ch)

    def test_nonfinite_points(self):
        self.reject(lambda p,f,ch:(p*np.nan,f,ch))

    def test_no_float32_implicit_approximation(self):
        self.reject(lambda p,f,ch:(p.astype('float32'),f,ch))

    def test_wrong_point_shape(self):
        self.reject(lambda p,f,ch:(p[:,:2],f,ch))

    def test_wrong_face_shape(self):
        self.reject(lambda p,f,ch:(p,f[:,:2],ch))

    def test_float_face_ids(self):
        self.reject(lambda p,f,ch:(p,f.astype('float64'),ch))

    def test_negative_indices(self):
        self.reject(lambda p,f,ch:(p,f-1,ch))

    def test_out_of_range_indices(self):
        self.reject(lambda p,f,ch:(p,f+len(p),ch))

    def test_empty_triangle_domain(self):
        self.reject(lambda p,f,ch:(p,f[:0],ch[:0]))

    def test_empty_selected_region_not_pass(self):
        self.reject(lambda p,f,ch:(p,f,np.zeros(len(f),bool)))

    def test_non_boolean_selection(self):
        self.reject(lambda p,f,ch:(p,f,ch.astype(int)))

    def test_bad_selection_length(self):
        self.reject(lambda p,f,ch:(p,f,ch[:-1]))

    def test_all_zero_radius_domain_not_pass(self):
        self.reject(lambda p,f,ch:(np.zeros_like(p),f,ch))

    def test_unrepresentable_numeric_extent(self):
        self.reject(lambda p,f,ch:(p*1e200,f,ch))


if __name__=='__main__':
    unittest.main()
