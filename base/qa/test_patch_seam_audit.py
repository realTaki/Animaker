"""Implementation contract fixtures, not evidence of character reconstruction."""
import unittest,numpy as np
from patch_seam_audit import audit_join
def surfaces(z=0.,outer=2.):
 A=np.array([[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]])
 FA=np.array([[0,1,2],[0,2,3]],int);B=np.r_[A,A*outer];B[4:,2]=z
 FB=[]
 for i in range(4):
  j=(i+1)%4;FB.extend([[j,i,i+4],[j,i+4,j+4]])
 N=np.tile([0.,0.,1.],(4,1));NB=np.tile([0.,0.,1.],(8,1));r=np.arange(4)
 return A,FA,N,B,np.array(FB,int),NB,r,r
class Contract(unittest.TestCase):
 def test_flat_and_scale(self):
  a=list(surfaces())
  for k in [1e-3,1.,1e3]:
   x=a.copy();x[0]=a[0]*k+[5,9,15];x[3]=a[3]*k+[5,9,15]
   r=audit_join(*x,position_tolerance=1e-7*k,units='test scaled unit')
   self.assertTrue(r['positionCompatible']);self.assertTrue(r['allHalfEdgesOpposite']);self.assertEqual(r['oppositeSideCount'],4)
   self.assertAlmostEqual(r['metrics']['physicalDihedralDeg']['max'],0)
 def test_render_normals_hide_real_turn(self):
  r=audit_join(*surfaces(z=.4),position_tolerance=1e-7,units='m')
  self.assertEqual(r['storedVertexNormalAngleDeg']['max'],0)
  self.assertGreater(r['metrics']['physicalDihedralDeg']['p95'],20)
  self.assertGreater(r['metrics']['storedNormalToBPlaneDeg']['p95'],20)
 def test_same_side_fold(self):
  r=audit_join(*surfaces(outer=.5),position_tolerance=1e-7,units='m')
  self.assertEqual(r['sameOrDegenerateSideCount'],4);self.assertGreater(r['metrics']['physicalDihedralDeg']['max'],170);self.assertEqual(r['metrics']['normalTurnRadPerUnit']['count'],0)
 def test_bad_mapping_and_invalid(self):
  a=list(surfaces())
  for x in [a[:6]+[np.array([0,2,1,3]),a[7]],a[:6]+[np.array([0,1,1,3]),a[7]],a[:1]+[a[1].astype(float)]+a[2:]]:
   with self.assertRaises(ValueError):audit_join(*x,position_tolerance=1e-7,units='m')
  b=a.copy();b[0]=a[0].copy();b[0][0,0]=np.nan
  with self.assertRaises(ValueError):audit_join(*b,position_tolerance=1e-7,units='m')
 def test_nonmanifold_seam_vertex_fans(self):
  a=list(surfaces());a[0]=np.r_[a[0],[[-2,-1,0],[-1,-2,0]]];a[1]=np.r_[a[1],[[0,4,5]]];a[2]=np.tile([0.,0.,1.],(6,1))
  with self.assertRaises(ValueError):audit_join(*a,position_tolerance=1e-7,units='m')
  # Closed tetrahedral fan attaches at the same boundary vertex, with zero
  # extra open edges; only the connected-link gate detects it.
  a=list(surfaces());a[0]=np.r_[a[0],[[-2,-1,0],[-1,-2,0],[-1,-1,-1]]];a[1]=np.r_[a[1],[[0,5,4],[0,4,6],[0,6,5],[4,5,6]]];a[2]=np.tile([0.,0.,1.],(7,1))
  with self.assertRaises(ValueError):audit_join(*a,position_tolerance=1e-7,units='m')
 def test_explicit_real_tolerance(self):
  for k in (0,2,3,5):
   a=list(surfaces());a[k]=a[k].astype(complex)
   with self.assertRaises(ValueError):audit_join(*a,position_tolerance=1e-7,units='m')
  for tol in (True,np.bool_(True),1+0j):
   with self.assertRaises(ValueError):audit_join(*surfaces(),position_tolerance=tol,units='m')
 def test_gap_and_crease_semantic(self):
  a=list(surfaces());a[3]=a[3]+[0,0,.001];a[5]=a[5].copy();a[5][:]=[0,1,0]
  r=audit_join(*a,position_tolerance=1e-7,units='m',seam_kind='intentional_crease')
  self.assertFalse(r['positionCompatible']);self.assertEqual(r['seamKind'],'intentional_crease');self.assertTrue(r['allHalfEdgesOpposite']);self.assertEqual(r['metrics']['normalTurnRadPerUnit']['count'],0)
if __name__=='__main__':unittest.main()
