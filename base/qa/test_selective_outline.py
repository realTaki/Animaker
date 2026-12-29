"""Analytic API contracts only. Native exact19-mask replay is separate."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

# Works in both repository and isolated optional-module preparation.
_spec=importlib.util.spec_from_file_location("selective_outline",Path(__file__).with_name("selective_outline.py"))
_mod=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
selective_outline_mask=_mod.selective_outline_mask

class SelectiveOutlineContracts(unittest.TestCase):
    def arrays(self):
        owner=np.ones((7,9),np.int32);z=np.full(owner.shape,.2);n=np.zeros(owner.shape+(3,));n[...,2]=1
        p=np.zeros_like(owner,bool);r=np.ones_like(p)
        return owner,z,n,p,r

    def test_same_shape_dtype_and_nonmutation(self):
        a=self.arrays();b=[v.copy() for v in a];o=selective_outline_mask(*a,.3)
        self.assertEqual(o.shape,(7,9));self.assertEqual(o.dtype,bool)
        for old,v in zip(b,a):np.testing.assert_array_equal(old,v)
        self.assertFalse(o.any())

    def test_exterior_strong_and_roi(self):
        a=list(self.arrays());a[0][:,0]=0;a[3][:,1:]=True;a[1][:,5:]+=.02
        a[4][0,:]=False
        o=selective_outline_mask(*a,.3)
        self.assertTrue(o[3,1]);self.assertTrue(o[3,5]);self.assertFalse(o[0].any())

    def test_protected_weak_edge(self):
        a=list(self.arrays());a[1][:,4:]+=.004
        self.assertTrue(selective_outline_mask(*a,.3).any())
        a[3][:]=True
        self.assertFalse(selective_outline_mask(*a,.3).any())

    def test_background_and_empty_roi(self):
        a=list(self.arrays());a[0][:]=0;a[2][:]=0
        self.assertFalse(selective_outline_mask(*a,.25).any())
        a=list(self.arrays());a[0][:,0]=0;a[4][:]=False
        self.assertFalse(selective_outline_mask(*a,.25).any())

    def test_reject_shape_owner_type_and_boolean_ROI(self):
        a=self.arrays()
        for i,v in [(0,a[0].astype(float)),(0,a[0].astype(bool)),(0,np.zeros((7,9),int)-1),
                    (0,np.ones((1,9),int)),(1,np.ones((7,8))),(2,np.ones((7,9,2))),
                    (3,np.zeros((7,9),np.uint8)),(4,np.ones((7,9),np.uint8))]:
            q=list(a);q[i]=v
            with self.subTest(i=i,shape=v.shape):
                with self.assertRaises(ValueError):selective_outline_mask(*q,.3)

    def test_reject_numeric_kind_or_nonfinite(self):
        a=self.arrays()
        for i,v in [(1,a[1].astype(complex)),(2,a[2].astype(object)),(1,a[1].astype(bool)),
                    (1,a[1]*np.inf),(2,a[2]+np.nan)]:
            q=list(a);q[i]=v
            with self.subTest(i=i,dtype=str(v.dtype)):
                with self.assertRaises(ValueError):selective_outline_mask(*q,.3)

    def test_reject_invalid_scale(self):
        for h in (0,-1,True,np.nan,np.inf,[.3],.2j):
            with self.subTest(h=h):
                with self.assertRaises(ValueError):selective_outline_mask(*self.arrays(),h)

    def test_reject_protected_background_and_nonunit_foreground(self):
        a=list(self.arrays());a[0][0,0]=0;a[3][0,0]=True
        with self.assertRaises(ValueError):selective_outline_mask(*a,.3)
        a=list(self.arrays());a[2][2,2]=0
        with self.assertRaises(ValueError):selective_outline_mask(*a,.3)

if __name__=='__main__': unittest.main()
