"""Synthetic geometry checks; no private reference media required."""
import unittest
import numpy as np
from mesh_fit import catmull_clark_map,semantic_mirror_controls
from multiview import project,edge_extent,unique_edges
from tangent_relax import tangent_relax,quality

class FittingTests(unittest.TestCase):
 def test_subdivision_affine(self):
  P=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)
  W,F=catmull_clark_map(4,[[0,1,2,3]])
  self.assertEqual(W.shape,(9,4));self.assertEqual(len(F),4)
  np.testing.assert_allclose(np.asarray(W.sum(1)).ravel(),1)
  np.testing.assert_allclose((W@P)[0],[-.75,-.75,0])
  np.testing.assert_allclose((W@P)[-1],[0,0,0])
  # A constant vector field must survive all subdivisions exactly.
  Q,F2=catmull_clark_map(W.shape[0],F)
  np.testing.assert_allclose(Q@W@np.ones(4),1)
 def test_projected_edge_extent(self):
  P=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)
  E=unique_edges([[0,1,2,3]])
  a=project(P,0,[.25,.0]);np.testing.assert_allclose(edge_extent(a,E,[-.5,0,.5]),[[-.75,1.25]]*3)
 def test_surface_relax_keeps_boundary(self):
  P=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[.45,.28,0]],float)
  F=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
  Q,lock,report=tangent_relax(P,F,np.zeros(5,bool),iterations=2,step=.5)
  np.testing.assert_array_equal(Q[:4],P[:4])
  self.assertEqual(lock.sum(),4);self.assertEqual(report['after']['flipped_vs_original'],0)
  self.assertEqual(report['after']['degenerate_count'],0)
  self.assertLess(np.linalg.norm(Q[4]),np.linalg.norm(P[4]))
  np.testing.assert_allclose(Q[:,2],0)

if __name__=='__main__':unittest.main()
