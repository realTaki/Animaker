from unittest import TestCase
import numpy as np
from base.fit.paired_eye_rails import visible_edge_samples
class Edges(TestCase):
 def test_concavity_is_not_convex_support(self):
  box=np.ones((10,11),bool);notch=box.copy();notch[:4,4:7]=False
  dirs=np.linspace(0,2*np.pi,96);supports=lambda m: np.max(np.argwhere(m)@np.stack([np.sin(dirs),np.cos(dirs)]),axis=0)
  np.testing.assert_allclose(supports(box),supports(notch))
  np.testing.assert_array_equal(visible_edge_samples(notch,[0,3,3.5,5,7,10],edge='upper'),[0,0,2,4,0,0])
 def test_novote_outside_or_hidden(self):
  m=np.ones((5,8),bool);m[:,4]=False;d=np.ones(8,bool);d[6]=False
  a=visible_edge_samples(m,[-1,3,3.5,4,4.5,5,5.5,6,7,8],domain=d,edge='lower')
  np.testing.assert_equal(a,[np.nan,4,np.nan,np.nan,np.nan,4,np.nan,np.nan,4,np.nan])
