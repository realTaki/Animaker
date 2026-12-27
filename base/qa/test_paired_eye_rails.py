import unittest,numpy as np
from base.fit.paired_eye_rails import station_ring,make_layers
class Rails(unittest.TestCase):
 def test_independent_temporal_tip_and_reordering(self):
  ap=np.array([[-2,0,1],[0,-1,1],[2,0,0],[0,1,1.]])
  outer=np.array([[-2.5,.2,1],[-.5,-1.8,1],[3.25,-.9,-.3],[1.1,.2,-.1],[-.4,1.4,.8]])
  a=station_ring(ap,[0,2],[5,3]);g=station_ring(outer,[0,2],[5,3])
  result=make_layers(a,g,clearance=0,protected_lower=[],depth_lift=.02)
  np.testing.assert_array_equal(result[0][5],outer[2]);np.testing.assert_array_equal(result[2][5],ap[2])
  # The historic same-spoke model would erase the independent wing's Y or choose
  # another boundary point. Test both non-collinearity and original Z.
  self.assertGreater(abs(a[5,0]*g[5,1]-a[5,1]*g[5,0]),1)
  self.assertEqual(result[0][5,2],-.3)
  g2=g.copy();g2[5]=[3.3,-1.,-.5];r2=make_layers(a,g2,clearance=0,protected_lower=[])
  np.testing.assert_array_equal(result[2],r2[2]);np.testing.assert_array_equal(result[0][1],r2[0][1])
 def test_winding_units_and_margin(self):
  a=np.array([[0,0,1.],[2.,0,1.],[2.,1.,0],[0.,1.,0]]);g=a.copy();g[:,0]+=.1
  for scale in (.001,1.,1000.):
   for rev in (1,-1):
    aa=a[::rev]*scale;gg=g[::rev]*scale;r=make_layers(aa,gg,clearance=.15*scale,protected_lower=np.arange(4))
    tang=np.roll(aa[:,:2],-1,0)-np.roll(aa[:,:2],1,0)
    nn=np.stack([tang[:,1],-tang[:,0]],axis=1);nn/=np.linalg.norm(nn,axis=1)[:,None];nn*=rev
    self.assertTrue(np.all(np.sum((r[0][:,:2]-aa[:,:2])*nn,1)>=.15*scale-1e-10*scale))
    np.testing.assert_allclose(np.sum((r[0][:,:2]-gg[:,:2])*tang,1),0,atol=1e-11*scale**2);np.testing.assert_array_equal(r[0][:,2],gg[:,2])
 def test_contract(self):
  a=np.array([[0,0,1.],[2,0,1],[2,1,0],[0,1,0]])
  for g,ids in ((a[::-1],[]),(a,[5]),(a,[1,1]),(a[:3],[])):
   with self.assertRaises(ValueError):make_layers(a,g,clearance=1,protected_lower=ids)
  with self.assertRaises(ValueError):station_ring(a,[0,2,1],[2,2,2])
 def test_unrepresentable_inputs_do_not_emit_nan(self):
  a=np.array([[0.,0,0],[1.,0,0],[1.,1,0],[0.,1,0]])
  repeated=np.vstack([a[:3],a[1],a[3]])
  for p in [repeated,1e155*(a+1)]:
   with self.assertRaises(ValueError): station_ring(p,[0,2],[3,3])
   with self.assertRaises(ValueError): make_layers(p,p,clearance=1,protected_lower=[1])
  with self.assertRaises(ValueError): station_ring(a,[0,2],[2,1000000])
  with self.assertRaises(ValueError): station_ring(a,[0,2],[1,1])
  # Distinct floating endpoints, but requested interior stations are not representable.
  pos=1.e15; near=np.array([[pos,pos,0],[pos+.125,pos,0],[pos+.125,pos+.125,0],[pos,pos+.125,0]])
  with self.assertRaises(ValueError): station_ring(near,[0,2],[12,12])
  with self.assertRaises(ValueError): station_ring(a.astype(str),[0,2],[2,2])
if __name__=='__main__':unittest.main()
