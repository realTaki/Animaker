"""Finite-matrix and weight contract guards; no synthetic experiment claim."""
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rig'))
from equivalent_skin_weights import qualify_equivalence,sum_equivalent_weights


def fixture():
    M=np.broadcast_to(np.eye(4),(2,8,4,4)).copy()
    rep=np.array([0,1,2,3,0,1,2,3]);support=np.arange(8)
    J=np.vstack([np.arange(8),[0,1,2,3,4,5,6,7]]).astype(np.uint16)
    W=np.array([[.125]*8,[.125,.125,.25,.5,0,0,0,0]],np.float32)
    return M,rep,support,J,W


class EquivalentTests(unittest.TestCase):
    def test_native_class_sum_and_custody(self):
        M,r,s,J,W=fixture();a=J.copy();b=W.copy();q=qualify_equivalence(M,r,s)
        j,w,rec=sum_equivalent_weights(J,W,M,r,s)
        np.testing.assert_array_equal(j[0],[0,1,2,3]);np.testing.assert_array_equal(w[0],[.25]*4)
        self.assertEqual(j[1].tobytes(),J[1,:4].tobytes());self.assertEqual(w[1].tobytes(),W[1,:4].tobytes())
        self.assertEqual(a.tobytes(),J.tobytes());self.assertEqual(b.tobytes(),W.tobytes());self.assertEqual(rec['affectedRows'],1)

    def fail_matrix(self,change):
        M,r,s,J,W=fixture();M,r,s=change(M,r,s)
        with self.assertRaises(ValueError):qualify_equivalence(M,r,s)

    def test_actual_different_transform(self):
        def edit(M,r,s):M[1,4,0,3]=.01;return M,r,s
        self.fail_matrix(edit)

    def test_nonfinite_matrix(self):
        def edit(M,r,s):M[0,0,0,0]=np.nan;return M,r,s
        self.fail_matrix(edit)

    def test_nonaffine_matrix(self):
        def edit(M,r,s):M[0,0,3,0]=.01;return M,r,s
        self.fail_matrix(edit)

    def test_singular_participating_transform(self):
        def edit(M,r,s):M[:,:,0,0]=0;return M,r,s
        self.fail_matrix(edit)

    def test_mapping_not_idempotent(self):
        self.fail_matrix(lambda M,r,s:(M,np.roll(r,1),s))

    def test_mapping_out_of_range(self):
        self.fail_matrix(lambda M,r,s:(M,r+100,s))

    def test_invalid_tolerance(self):
        M,r,s,J,W=fixture()
        with self.assertRaises(ValueError):qualify_equivalence(M,r,s,1e-3)

    def test_duplicate_support(self):
        self.fail_matrix(lambda M,r,s:(M,r,np.array([0,0])))

    def test_more_than_four_classes(self):
        M,r,s,J,W=fixture();r=np.arange(8);q=qualify_equivalence(M,r,s)
        with self.assertRaises(ValueError):sum_equivalent_weights(J,W,M,r,s)

    def test_missing_support(self):
        M,r,s,J,W=fixture();s=s[:-1];q=qualify_equivalence(M,r,s)
        with self.assertRaises(ValueError):sum_equivalent_weights(J,W,M,r,s)

    def fail_weights(self,change):
        M,r,s,J,W=fixture();q=qualify_equivalence(M,r,s);J,W=change(J,W)
        with self.assertRaises(ValueError):sum_equivalent_weights(J,W,M,r,s)

    def test_invalid_zero_joint(self):
        def edit(J,W):J[1,-1]=90;return J,W
        self.fail_weights(edit)

    def test_nonfinite_weight(self):
        def edit(J,W):W[0,0]=np.nan;return J,W
        self.fail_weights(edit)

    def test_negative_weights(self):
        def edit(J,W):W[0,0]=-.125;return J,W
        self.fail_weights(edit)

    def test_zero_sum(self):
        def edit(J,W):W[0]=0;return J,W
        self.fail_weights(edit)

    def test_positive_second_set_protected(self):
        def edit(J,W):W[1,4]=W[1,3];W[1,3]=0;return J,W
        self.fail_weights(edit)

    def test_require_float32_storage(self):
        self.fail_weights(lambda J,W:(J,W.astype(np.float64)))

    def test_unsupported_slot_count(self):
        self.fail_weights(lambda J,W:(J[:,:7],W[:,:7]))

    def test_distinct_tie_order(self):
        M,r,s,J,W=fixture();q=qualify_equivalence(M,r,s)
        W[0]=[.05,.05,.1,.3,.05,.05,.1,.3]
        j,w,_=sum_equivalent_weights(J,W,M,r,s)
        np.testing.assert_array_equal(j[0],[3,2,0,1])

    def test_non_array_receipt(self):
        M,r,s,J,W=fixture()
        with self.assertRaises(ValueError):sum_equivalent_weights(J,W,{},r,s)

if __name__=='__main__':unittest.main()
