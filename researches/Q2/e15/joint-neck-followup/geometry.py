"""Six fixed C2 controls and fixed-y section projection; no view-specific changes."""
from common import *
import collections
import sys
sys.path.insert(0,str(D/'pinned-fit'))
from head_neck import before_collar
H=float(CFG['H'])
def S(t):
 t=np.clip(t,0,1);return t**3*(10+t*(-15+6*t))
def basis(P):
 q=P.reshape(73,73,3).astype(float)*H
 r=np.arange(72)
 B0=S((r-48)/8)*(1-S((r-57)/14))
 B1=S((r-48)/23)
 x=q[:72,:,0];z=q[:72,:,2];zmin=z.min(1);zmax=z.max(1);zc=(zmin+zmax)/2
 xn=x/np.maximum(np.abs(x).max(1),1e-12)[:,None];zn=(z-zc[:,None])/np.maximum((zmax-zmin)/2,1e-12)[:,None]
 y=-q[:72,:,1]/H
 start=CFG['protected_yH_back_side']+(CFG['protected_yH_front']-CFG['protected_yH_back_side'])*S((zn-CFG['frontness_start'])/CFG['frontness_span'])
 w=S((y-start)/CFG['activation_yH_span'])
 K=np.zeros((73,73,3,6),float)
 for i,b in enumerate([B0,B1]):
  K[:72,:,0,i]=b[:,None]*w*xn
  K[:72,:,2,2+i]=b[:,None]*w*zn
  K[:72,:,2,4+i]=b[:,None]*w
 K[:72,72]=K[:72,0];K[72,:,:]=K[71].mean(0)[None,:,:]
 # The exact existing final cap point is a re-centred flat cut; B uses the same operation.
 return K.reshape(-1,3,6)
class Geometry:
 def __init__(self,R):
  self.P=R['P'].astype(float)*H;self.F=R['F'].astype(int);self.K=basis(R['P']);self.rawedges=np.unique(np.sort(np.vstack([self.F[:,[i,(i+1)%3]] for i in range(3)]),axis=1),axis=0)
  self.W,self.rep,self.iv=np.unique(R['P'],axis=0,return_index=True,return_inverse=True);self.iv=self.iv.reshape(-1);self.W=self.P[self.rep];self.WK=self.K[self.rep];assert np.array_equal(self.K,self.WK[self.iv]);self.f=self.iv[self.F]
  edges=collections.defaultdict(list)
  for i,g in enumerate(self.f):
   for l,r in zip(g,np.roll(g,-1)):edges[tuple(sorted((int(l),int(r))))].append(i)
  assert all(len(x)==2 for x in edges.values());self.edges=np.array(list(edges));self.adj=np.array(list(edges.values()));rows=self.rep[self.f]//73
  self.joint=(rows[self.adj].max((1,2))>=48)&(rows[self.adj].max((1,2))<72)
  self.neck=(rows[self.adj].max((1,2))>=59)&(rows[self.adj].max((1,2))<72)
  self.jfaces=np.unique(self.adj[self.joint]);self.jmap=np.searchsorted(self.jfaces,self.adj[self.joint]);self.jf=self.f[self.jfaces]
 def section(self,y):
  down=-self.P[:,1];l,r=self.rawedges.T
  hit=(np.minimum(down[l],down[r])<=y)&(np.maximum(down[l],down[r])>y);l,r=l[hit],r[hit];assert len(l)
  t=(y-down[l])/(down[r]-down[l])
  return self.P[l]+t[:,None]*(self.P[r]-self.P[l]),self.K[l]+t[:,None,None]*(self.K[r]-self.K[l])
 def fair(self,q):
  T=(self.W+np.einsum('vdk,k->vd',self.WK,q))[self.jf]
  n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
  return n[self.jmap[:,0]]-n[self.jmap[:,1]]
 def vertices(self,q):
  return (self.P+np.einsum('vdk,k->vd',self.K,q))/H
 def actual(self,q,R):
  P=self.vertices(q).astype('<f4');protect=~np.any(self.K!=0,axis=(1,2))
  P[protect]=R['P'][protect];P[:,1]=R['P'][:,1]
  # Same exact physical vertex identity even at original cap and UV seam.
  assert np.array_equal(P,P[self.rep][self.iv]);assert len(np.unique(P,axis=0))==len(self.rep)
  w=P[self.rep].astype(float);g=w[self.f]
  fn=np.cross(g[:,1]-g[:,0],g[:,2]-g[:,0]);assert np.isfinite(fn).all()
  n=np.zeros_like(w)
  for i in range(3):np.add.at(n,self.f[:,i],fn)
  n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
  changed=np.any(P!=R['P'],axis=1)
  incident=np.zeros(len(w),bool);incident[self.f[np.any(changed[self.F],axis=1)].ravel()]=True
  N=R['N'].copy();support=incident[self.iv];N[support]=n[self.iv][support].astype('<f4')
  return P,N,protect,support
def observations(mask,yaw,origin):
 L=CFG['neck_limits'];yr=np.arange(int(min(L['front'],L['back'])-.2*H),int(max(L['front'],L['back'])))+.5
 start=int(yr[0]);left=np.where(mask.any(1),mask.argmax(1),np.nan)[start:start+len(yr)]
 right=np.where(mask.any(1),mask.shape[1]-mask[:,::-1].argmax(1),np.nan)[start:start+len(yr)]
 raw=np.array([left,right]);e=raw-origin
 s=np.sin(np.radians(yaw));fs=(s>.25,s<-.25)
 common=before_collar(e,yr,H)&np.isfinite(e)
 grad=np.abs(np.gradient(np.nan_to_num(e),axis=1))
 neck=common&(grad<.6)&np.array([(yr>L['chin'])&(yr<(L['front']if f else L['back']))for f in fs])
 jaw=common&(grad<CFG['jaw_max_gradient'])&(yr[None,:]>=CFG['jaw_min_yH']*H)&(yr[None,:]<=L['chin'])&((np.arange(len(yr))[None,:]-np.flatnonzero(yr>=CFG['jaw_min_yH']*H)[0])%CFG['jaw_stride']==0)
 out=[]
 for group,ok in [('neck',neck),('jaw',jaw)]:
  for j,i in zip(*np.nonzero(ok)):out.append((group,int(j),float(yr[i]),float(raw[j,i])))
 return out
def camera_raw(yaw):
 c=CFG['fixed_cameras'];r=np.radians(yaw);return c['axis']+c['rigid_x_offset_px']*np.cos(r)-c['surface_center_z_px']*np.sin(r),np.array([np.cos(r),0.,-np.sin(r)])
