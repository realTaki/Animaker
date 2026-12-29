"""Neutral source-only extraction; actual original ordered anchor section and raster isolation."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from PIL import Image
D=Path(__file__).resolve().parent; ROOT=D.parents[1]; SOURCE=ROOT/'cloud-source'
sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(ROOT));sys.path.insert(0,str(SOURCE/'base/qa'))
from donor_probe import FBX,text,properties,polies,components
from render_native_subset import Camera,raster,clay
from strict_crossing_gate import exact,cross_exact
KEYS=(1975,2011); N=384;SPAN=.20
NAMES=('Body','Hair_ahoge','Hair_back','Hair_front','Hair_side','dog_ear')
HELD_ROOT=((30,20),(135,-20),(-45,20)); HELD_GLOBAL=((22,15),(78,-18),(-68,16),(158,-15))
hf=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ah=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def raw():
 r=(SOURCE/'Akane-PC1.1-author.fbx').read_bytes();assert hashlib.sha256(r).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926';return r
def load():
 f=FBX(raw());o={n.props[0]:n for n in f.tree('Objects').kids if n.props and isinstance(n.props[0],int)};inc=collections.defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C' and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):inc[n.props[2]].append(n.props[1])
 def children(m,n,s=None):return [o[i]for i in inc[m]if i in o and o[i].name==n and(s is None or text(o[i].props[2])==s)]
 sel={}
 for m in o.values():
  if m.name!='Model' or text(m.props[1]) not in NAMES:continue
  name=text(m.props[1]);g=children(m.props[0],'Geometry','Mesh')[0];p=properties(m);assert not any(k in p for k in ('GeometricTranslation','GeometricRotation','GeometricScaling','PreRotation','PostRotation'))
  R=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True)
  P=R.apply(g.value('Vertices').reshape(-1,3)*np.array(p.get('Lcl Scaling',[1,1,1])))+np.array(p.get('Lcl Translation',[0,0,0]))
  F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
  skin=[]
  for sk in children(g.props[0],'Deformer','Skin'):
   for c in children(sk.props[0],'Deformer','Cluster'):
    ix=c.value('Indexes'); w=c.value('Weights'); bone=children(c.props[0],'Model')
    if ix is not None and w is not None:skin.append((text(bone[0].props[1])if bone else text(c.props[1]),ix,w))
  sel[name]=(P,F,T,skin)
 assert set(sel)==set(NAMES)
 return sel,{'sourceAnimStacks':[text(n.props[1])for n in o.values()if n.name=='AnimationStack']}
def root_frame(P,F):
 raw=F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2);E,fx,iv,ct=np.unique(np.sort(raw,axis=1),axis=0,return_index=True,return_inverse=True,return_counts=True)
 bd=raw[fx[ct==1]]; d={int(a):int(b)for a,b in bd}; assert len(d)==len(bd)==7 and set(d)==set(d.values())
 ss=[min(d)]
 while d[ss[-1]]!=ss[0]:
  ss.append(d[ss[-1]]);assert len(ss)<=7
 assert len(ss)==7
 rr=np.array(ss);Q=P[rr];C=Q.mean(0);r=Q-C;u=np.cross(r,np.roll(r,-1,axis=0)).sum(0);t=u/np.linalg.norm(u);_,sv,Vh=np.linalg.svd(r,full_matrices=False);w=Vh[0];a=np.flatnonzero(abs(w)>1e-8)[0];w*=np.sign(w[a]);w-=t*(w@t);w/=np.linalg.norm(w);b=np.cross(w,t)
 assert np.linalg.det(np.array([w,t,b]))>.99999
 return rr,Q,C,np.array([w,t,b]),E,ct,raw,iv,fx,sv
def near(q,T):
 a,b,c=T.transpose(1,0,2);u=b-a;v=c-a;r=q-a
 A=(u*u).sum(1); B=(u*v).sum(1); Dd=(v*v).sum(1);g=(r*u).sum(1);j=(r*v).sum(1);den=A*Dd-B*B
 s=np.divide(Dd*g-B*j,den,out=np.zeros_like(den),where=den>1e-30);t=np.divide(A*j-B*g,den,out=np.zeros_like(den),where=den>1e-30);x=a+s[:,None]*u+t[:,None]*v
 d=np.where((s>=0)&(t>=0)&(s+t<=1)&(den>1e-30),np.linalg.norm(q-x,axis=1),np.inf)
 for aa,bb in [(a,b),(b,c),(c,a)]:
  uu=bb-aa;l=(uu*uu).sum(1);v=np.clip(np.divide(((q-aa)*uu).sum(1),l,out=np.zeros_like(l),where=l>0),0,1)
  np.minimum(d,np.linalg.norm(q-aa-v[:,None]*uu,axis=1),out=d)
 return float(d.min()),int(d.argmin())
def extract(sel,key):
 P,F,T,skin=sel['Hair_back']; cc=components(P,F,True);c=next(x for x in cc if x['root']==key);pol=[F[k]for k in c['rawFaceIndices']];St=np.array([[q[0],q[j],q[j+1]]for q in pol for j in range(1,len(q)-1)]);ti=np.flatnonzero(np.all(np.isin(T,np.unique(St)),axis=1));assert np.array_equal(T[ti],St)and len(ti)==133
 V,ix=np.unique(St,return_inverse=True);I=ix.reshape(-1,3);Q=P[V];rr,R,C,L,E,ct,raw,iv,fx,sv=root_frame(Q,I)
 adj=coo_matrix((np.ones(2*len(E)),(np.hstack([E[:,0],E[:,1]]),np.hstack([E[:,1],E[:,0]]))),shape=(len(Q),len(Q))).tocsr()
 layers=shortest_path(adj,directed=False,indices=rr,unweighted=True).min(axis=0).astype(int)
 # exact stable host face IDs (owner + original triangulated row), assembled target first on ties
 p0=[]; f0=[]; hids=[];off=0
 for k in NAMES:
  PP,FF,TT,_=sel[k]; ii=np.arange(len(TT))
  if k=='Hair_back':ii=ii[~np.isin(ii,ti)]
  p0.append(PP);f0.append(TT[ii]+off);hids.extend([(k,int(j))for j in ii]);off+=len(PP)
 HP=np.concatenate(p0);HF=np.concatenate(f0)
 membership=[];total=np.zeros(len(V))
 for name,J,W in skin:
  d=np.zeros(len(P));d[J]=W;val=d[V];total+=val
  if np.any(val>0):membership.append({'bone':name,'nonzero':int(np.count_nonzero(val)),'min':float(val.min()),'max':float(val.max()),'rootActive':int(np.count_nonzero(val[rr]))})
 return dict(P=Q,I=I,root=rr,rootP=R,C=C,L=L,E=E,ct=ct,raw=raw,iv=iv,fx=fx,sv=sv,layers=layers,sourceTri=ti,sourceV=V,hostP=HP,hostF=HF,hostIDs=hids,skin=membership,weightSum=[float(total.min()),float(total.max())])
def root_cam(c,yaw,pitch=0,N=N):
 target=c['C']+c['L'][1]*.06
 cam=Camera(target,SPAN,yaw=yaw,pitch=pitch,size=(N,N));# generic yaw about local tangent
 cam.axes=cam.axes@c['L'];return cam
def glob_cam(c,yaw,pitch=0,N=N):return Camera(c['C']+c['L'][1]*.06,SPAN,yaw=yaw,pitch=pitch,size=(N,N))
def cam_from(d):
 c=Camera(d['target_m'],d['picture_height_m'],size=tuple(reversed(d['pixels'])));c.axes=np.array(d['axes_right_up_back']);return c
def isolated(c,cam):
 p=cam(c['P']);h,_,z=raster(p,c['I'],cam.size);return h,z
def assembled(c,cam):
 P=np.vstack((c['P'],c['hostP']));I=np.vstack((c['I'],c['hostF']+len(c['P'])));hit,_,dep=raster(cam(P),I,cam.size);return hit,dep,P,I
