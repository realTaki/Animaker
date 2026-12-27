import unittest,numpy as np
from scratch.pilot.adapters.fit.rest_paint import fit_field
from scratch.pilot.adapters.fit.surface_safety import audit
class RestPaintTests(unittest.TestCase):
 def test_linear_coordinate_system(self):
  rng=np.random.default_rng(5);p=rng.random((900,3))*[2,1,6]+[.1,1,3];y=.2*p[:,0]-.1*p[:,1]+.03*p[:,2]
  field,fit=fit_field(p,y,[[.1,1,3],[2.1,2,9]],[3,3,5],smooth=1.,ridge=0.)
  self.assertLess(abs(fit-y).max(),1e-4);self.assertEqual(len(field),45)
 def test_crossing_not_just_manifold(self):
  a=np.array([[-1,-1,0],[1,-1,0],[0,1,0],[0,0,-1],[0,.1,1],[.5,.2,-.8]])
  self.assertEqual(audit(a,[[0,1,2],[3,4,5]])['strictCrossings'],1)
