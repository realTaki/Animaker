"""Independent actual two-rigid-transform approximate DQ blend, no source motion target fit."""
import sys,numpy as np,json
from scipy.spatial.transform import Rotation
from constants import *
sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB

def qmul(a,b):
 a=np.asarray(a);b=np.asarray(b);av=a[...,:3];bv=b[...,:3];aw=a[...,3:];bw=b[...,3:]
 return np.concatenate((aw*bv+bw*av+np.cross(av,bv),aw*bw-np.sum(av*bv,axis=-1,keepdims=True)),axis=-1)
def conj(q):return q*np.array([-1.,-1.,-1.,1.])
def rotate(q,p):
 v=np.concatenate((p,np.zeros(p.shape[:-1]+(1,))),axis=-1)
 return qmul(qmul(q,v),conj(q))[...,:3]
def dqs(P,N,M,w):
 # Two rigid known native skin transforms convert to unit real/dual quaternion.
 R=M[:,:3,:3];v=M[:,:3,3];s=np.linalg.svd(R,compute_uv=False)
 if abs(s-1).max()>1e-4 or np.any(np.linalg.det(R)<=0):raise ValueError('native transform nonrigid')
 q=Rotation.from_matrix(R).as_quat();d=.5*qmul(np.column_stack((v,np.zeros(2))),q)
 if q[0]@q[1]<0:q[1]*=-1;d[1]*=-1
 qr=w@q;qd=w@d;L=np.linalg.norm(qr,axis=1,keepdims=True)
 if np.any(L<1e-8):raise ValueError('degenerate quaternion blend')
 qr/=L;qd/=L;qd-=np.sum(qr*qd,axis=1,keepdims=True)*qr
 return rotate(qr,P)+2*qmul(qd,conj(qr))[...,:3],rotate(qr,N)
class Wrist:
 def __init__(self,g):
  self.g=g;self.node,_,_,self.p=next(q for q in g.surfaces()if q[2]==NAME);self.jdoc=g.nodes[self.node];self.at=self.p['attributes'];self.P=g.array(self.at['POSITION']);self.N=g.array(self.at['NORMAL']);self.F=g.triangles(NAME,self.p);self.skin=g.doc['skins'][self.jdoc['skin']];jn=[g.nodes[q]['name']for q in self.skin['joints']];self.ij=[jn.index(BONE0),jn.index(BONE1)]
  jid=g.array(self.at['JOINTS_0']).astype(int);w=g.array(self.at['WEIGHTS_0']);w=w/w.sum(1,keepdims=True);a=np.sum(w*(jid==self.ij[0]),1);b=np.sum(w*(jid==self.ij[1]),1);other=np.sum(w*((jid!=self.ij[0])&(jid!=self.ij[1])),1);self.sel=(a>1e-6)&(b>1e-6)&(a+b>1-1e-6);assert self.sel.sum()==429 and np.all(other[self.sel]==0)
  self.ids=np.flatnonzero(self.sel);self.weights=np.stack((a[self.sel],b[self.sel]),1);self.weights/=self.weights.sum(1,keepdims=True)
  self.ib=g.array(self.skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)[self.ij];self.nodes=np.asarray(self.skin['joints'])[self.ij];self.rest=g.world();axis=self.rest[self.nodes[1]][:3,3]-self.rest[self.nodes[0]][:3,3];self.axis=axis/np.linalg.norm(axis)
  x=np.cross(self.axis,[0,0,1]);x/=np.linalg.norm(x);z=np.cross(x,self.axis);self.frame=np.stack((x,self.axis,z),axis=1)
 def pose(self,clip,t):
  world=self.g.world(moved=self.g._at_time(clip,t));m=np.stack([world[n]for n in self.nodes])@self.ib
  return world,m
 def direct(self,clip,t):
  world,m=self.pose(clip,t);P,N=dqs(self.P[self.ids],self.N[self.ids],m,self.weights)
  lin=np.einsum('vj,jab->vab',self.weights,m)
  return P,N,lin
 def camera(self,clip,t):
  world,m=self.pose(clip,t);r=Rotation.from_matrix(m[0,:3,:3]).as_matrix();return world[self.nodes[1]][:3,3],r@self.frame
def held(g):
 out={}
 for clip,vals in CLIPS.items():
  t=g.clip_keys(clip);rows=[]
  for f in vals:
   j=int(np.argmin(abs(t-f/60)));assert abs(t[j]-f/60)<1e-6 and j+1<len(t)
   rows.append({'frame60':f,'time':float(t[j]),'midpoint':float((t[j]+t[j+1])*.5),'next':float(t[j+1])})
  out[clip]=rows
 return out
