import hashlib, json, math, struct
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import lsmr
from scipy.ndimage import binary_fill_holes,label
from PIL import Image
import sys
D=Path(__file__).resolve().parent;S=D.parent/'study'
sys.path.insert(0,str(D.parent/'base/qa'))
from strict_crossing_gate import exact
CAM=json.loads((S/'cameras.json').read_text())
SCALE=362.; PIXY=429.; cx=240.; cy=260.
H=.34*SCALE/520
# An independent, editable cube-face cage. Bottom centre opens into a neck.
n=8; pos=[]; P=[]; Q=[]; indx={}
def point(k):
 if k not in indx:
  indx[k]=len(P);pos.append(k);P.append(np.asarray(k,float)/n)
 return indx[k]
for axis in range(3):
 u,v=[x for x in range(3) if x!=axis]
 for sign in (-1,1):
  for j in range(-n,n,2):
   for i in range(-n,n,2):
    if axis==1 and sign==-1 and -4<=i<4 and -4<=j<4:continue
    f=[]
    for a,b in [(i,j),(i+2,j),(i+2,j+2),(i,j+2)]:
     k=[0,0,0];k[axis]=sign*n;k[u]=a;k[v]=b;f.append(point(tuple(k)))
    p=np.array([P[x] for x in f]);nr=np.cross(p[1]-p[0],p[2]-p[0])
    if nr@np.mean(p,axis=0)<0:f=f[::-1]
    Q.append(f)
cube=np.array(P);d=cube/np.linalg.norm(cube,axis=1)[:,None];x,y,z=d.T
# Smooth lower-front displacement / raised posterior underjaw; broad cranial
# shape maintained away from actual nasal apex.
lower=(1-np.tanh((y+.32)/.32))/2
front=(1+np.tanh(z/.25))/2.
X=.347*x*(1-.15*lower*(.6+.4*front))
Y=.52+.48*y+.115*lower*np.maximum(-z,0)-.16*lower*np.maximum(z,0)
Z=.035+.435*z+.10*lower*front*(1-np.clip(np.abs(x),0,1)**2)
# Localized central physical tip, not copied across horizontal section.
Z+=.050*np.exp(-((X/.044)**2+((Y-.265)/.053)**2))*front
P=np.stack([X,Y,Z],axis=1).tolist()
E=defaultdict(list)
for k,f in enumerate(Q):
 for a,b in zip(f,np.roll(f,-1)):E[tuple(sorted([a,b]))].append((a,b))
edge={a:b for e,l in E.items() if len(l)==1 for a,b in l};start=min(edge);bd=[start]
while edge[bd[-1]]!=start:bd.append(edge[bd[-1]])
assert len(bd)==len(edge)==16
# Tube surface from existing bottom ring to one intermediate neck transition
# and an actual open boundary. Oriented opposite each original halfedge.
rings=[bd]
for z0,yy,rx,rz in [(-.105,-.015,.153,.147),(-.105,-.133,.140,.139)]:
 rr=[]
 for k in bd:
  a=math.atan2(cube[k,2],cube[k,0]);rr.append(len(P));P.append([rx*math.cos(a),yy, z0+rz*math.sin(a)])
 rings.append(rr)
for a,b in zip(rings[:-1],rings[1:]):
 for i in range(len(a)):Q.append([a[(i+1)%len(a)],a[i],b[i],b[(i+1)%len(a)]])
P0=np.array(P,float);Q=np.array(Q,int)
# Exact mirrored low-vertex map (same physical x symmetry, not per-view).
from scipy.spatial import cKDTree
sym=cKDTree(P0).query(P0*[-1,1,1])
assert sym[0].max()<1e-12
sym=sym[1]
def cc(P,Q):
 nv=len(P);edges=defaultdict(list);inc=[[] for _ in range(nv)];el=[[] for _ in range(nv)]
 for i,f in enumerate(Q):
  for a,b in zip(f,np.roll(f,-1)):edges[tuple(sorted([a,b]))].append(i);inc[a].append(i)
 ed=list(edges);lookup={x:i for i,x in enumerate(ed)}
 for i,(a,b) in enumerate(ed):el[a].append(i);el[b].append(i)
 rows=[]
 for i in range(nv):
  e=[ed[j] for j in el[i] if len(edges[ed[j]])==1]
  if e:
   assert len(e)==2
   ns=[a if b==i else b for a,b in e];rows.append({i:.75,ns[0]:.125,ns[1]:.125});continue
  r=defaultdict(float);f=inc[i];n=len(f);r[i]+=(n-3)/n
  for j in f:
   for a in Q[j]:r[a]+=1/(4*n*n)
  for j in el[i]:
   for a in ed[j]:r[a]+=1/(n*n)
  rows.append(r)
 for a,b in ed:
  f=edges[a,b]
  if len(f)==1:rows.append({a:.5,b:.5});continue
  r=defaultdict(float);r[a]+=.25;r[b]+=.25
  for j in f:
   for k in Q[j]:r[k]+=.0625
  rows.append(r)
 for f in Q:rows.append(dict.fromkeys(f,.25))
 rr=[];cc=[];vv=[]
 for i,r in enumerate(rows):
  for j,v in r.items():rr.append(i);cc.append(j);vv.append(v)
 S=sp.csr_matrix((vv,(rr,cc)),shape=(len(rows),nv));assert np.max(np.abs(S.sum(1)-1))<1e-12
 J=[]
 for i,f in enumerate(Q):
  ep=[nv+lookup[tuple(sorted([a,b]))] for a,b in zip(f,np.roll(f,-1))]
  fc=nv+len(ed)+i
  for k,a in enumerate(f):J.append([a,ep[k],fc,ep[(k-1)%4]])
 return S,np.array(J)
C,F=cc(P0,Q)
T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]);U=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]],F[:,[0,2]]]),axis=1),axis=0)
# Source-only locked target observations; don't read oblique source during fit.
def obs(i):
 r,g,b=np.asarray(Image.open(D/f'source-{i}.png'),int).transpose(2,0,1)
 raw=(r-b>14)&(r>115)&(g>75)&(b>55);lab,_=label(raw);ct=np.bincount(lab.ravel());ct[0]=0;m=binary_fill_holes(lab==ct.argmax())
 out=[]
 for y in range(73,426,6):
  if i in (0,3) and 258<=y<=351:continue
  if i in (1,5) and 265<=y<=345:continue
  q=np.flatnonzero(m[y])
  if len(q)>18:out.extend([(y,float(q[0])+.5,0),(y,float(q[-1])+.5,1)])
 return out
def support(p,i,y):
 a=np.deg2rad(CAM[i]['yaw']);r=np.array([np.cos(a),0,-np.sin(a)])
 v=C@p;xp=v@r*SCALE+cx; yp=PIXY-v[:,1]*SCALE
 ay,by=yp[U[:,0]],yp[U[:,1]]
 q=np.flatnonzero((np.minimum(ay,by)<=y+.5)&(np.maximum(ay,by)>y+.5))
 if not len(q):return []
 e=U[q];t=(y+.5-yp[e[:,0]])/(yp[e[:,1]]-yp[e[:,0]]);xs=xp[e[:,0]]*(1-t)+xp[e[:,1]]*t
 out=[]
 for j in [np.argmin(xs),np.argmax(xs)]:
  a0,b0=e[j];tt=t[j];w=C[a0]*(1-tt)+C[b0]*tt
  slope=np.clip((xp[b0]-xp[a0])/(yp[b0]-yp[a0]),-3,3)
  grad=r.copy();grad[1]=slope
  out.append((float(xs[j]),w,grad))
 return out
N=len(P0);adj=defaultdict(set)
for f in Q:
 for a,b in zip(f,np.roll(f,-1)):adj[a].add(b);adj[b].add(a)
rr=[];cc0=[];vv=[]
for i in range(N):
 rr.append(i);cc0.append(i);vv.append(1.)
 for j in adj[i]:rr.append(i);cc0.append(j);vv.append(-1/len(adj[i]))
L=sp.csr_matrix((vv,(rr,cc0)),shape=(N,N))
L3=sp.kron(L,sp.eye(3),format='csr');I3=sp.eye(N*3,format='csr')
fixed=np.array(rings[-1]+rings[-2]); pin=np.repeat(np.isin(np.arange(N),fixed),3)
fitids=[0,2,3,4];tr={i:obs(i) for i in fitids}
P=P0.copy();hist=[]
def metric(p,i,rows):
 errs=[]
 for y,tx,lr in rows:
  z=support(p,i,y)
  if len(z):errs.append(abs(z[lr][0]-tx))
 return {'maePx':float(np.mean(errs)),'n':len(errs),'requested':len(rows)}
for iteration in range(8):
 aa=[];bb=[]
 for i in fitids:
  for y,tx,lr in tr[i]:
   z=support(P,i,y)
   if not len(z):continue
   px,w,j=z[lr]; err=(tx-px)/SCALE;wt=min(1,8/max(abs(tx-px),1))
   aa.append(sp.kron(w,sp.csr_matrix(j.reshape(1,3)),format='csr')*np.sqrt(wt));bb.append(err*np.sqrt(wt))
 # Global displacement fairness, absolute near-neighbour drift and pinning.
 A=sp.vstack([sp.vstack(aa),2.6*L3,.24*I3,20*I3[pin]],format='csr')
 b=np.r_[bb, -2.6*(L3@(P-P0).ravel()), -.24*(P-P0).ravel(),np.zeros(pin.sum())]
 dlt=lsmr(A,b,atol=1e-7,btol=1e-7,maxiter=400)[0].reshape(-1,3)
 dlt[fixed]=0;dlt=(dlt+dlt[sym]*[-1,1,1])/2
 m=np.linalg.norm(dlt,axis=1);dlt*=np.minimum(1,.022/np.maximum(m,1e-15))[:,None]
 P+=.7*dlt
 hist.append({'iteration':iteration+1,'fit':{str(i):metric(P,i,tr[i]) for i in fitids},'maxDeltaH':float(np.linalg.norm(P-P0,axis=1).max())})
 print(hist[-1],flush=True)
# Freeze before regression metrics.
np.savez(D/'candidate.npz',P0=P0,controls=P,quads=Q,high=C@P,triangles=T)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
(D/'candidate-freeze.json').write_text(json.dumps({'protocol':sha(D/'protocol.md'),'driver':sha(__file__),'candidate':sha(D/'candidate.npz'),'fit':hist},indent=2)+'\n')
# Canonical exact strict check over actual Float32 export coordinates.
p=C@P;world=p*H+np.array([0,1.554-(PIXY-cy)/SCALE*H,-.006]);world=world.astype(np.float32)
t=world[T].astype(float);nr=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(nr,axis=1);normal=nr/area[:,None]
e=defaultdict(list)
for i,f in enumerate(T):
 for a,b in zip(f,np.roll(f,-1)):e[tuple(sorted([a,b]))].append((i,a,b))
bde=[k for k,v in e.items() if len(v)==1];bad=[k for k,v in e.items() if len(v)>2 or len(v)==2 and v[0][1:]!=v[1][1:][::-1]]
pairs=exact(world.astype(float),T,np.ones(len(T),bool))
dihedral=[]
for ed,v in e.items():
 if len(v)!=2:continue
 (a,*_),(b,*_)=v;mid=p[list(ed)].mean(0)
 if abs(mid[0])<.29 and .1<mid[1]<.50 and mid[2]>.10:dihedral.append(np.degrees(np.arccos(np.clip(normal[a]@normal[b],-1,1))))
report={'scope':'independent candidate no eye/ear/mouth/rig, approximate fixed same-camera source prior; no source 3D truth',
 'controls':N,'quads':len(Q),'highVertices':len(p),'triangles':len(T),'boundaryEdges':len(bde),'badEdges':len(bad),'minArea2World':float(area.min()),'strict':len(pairs),
 'strictPairs':np.asarray(pairs).tolist(),'midfaceNormalTurns':{'count':len(dihedral),'p95':float(np.percentile(dihedral,95)),'max':float(np.max(dihedral)),'over40':int(np.sum(np.array(dihedral)>40))},
 'sourceMetrics':{str(i):{'init':metric(P0,i,obs(i)),'candidate':metric(P,i,obs(i))}for i in range(6)}}
(D/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
# Minimal ordinary GLB, exact actual same world-space registered camera.
ns=np.zeros_like(world,dtype=float)
for k in range(3):np.add.at(ns,T[:,k],nr)
ns=(ns/np.linalg.norm(ns,axis=1)[:,None]).astype(np.float32)
def pack(name,P,N,T):
 B=bytearray();bv=[];acc=[]
 def put(a,ty,typ,target):
  B.extend(b'\0'*((-len(B))%4));i=len(bv);off=len(B);buf=np.ascontiguousarray(a).tobytes();B.extend(buf)
  bv.append({'buffer':0,'byteOffset':off,'byteLength':len(buf),'target':target})
  d={'bufferView':i,'componentType':ty,'count':len(a),'type':typ}
  if i==0:d.update(min=P.min(0).tolist(),max=P.max(0).tolist())
  acc.append(d);return i
 put(P.astype('<f4'),5126,'VEC3',34962);put(N.astype('<f4'),5126,'VEC3',34962);put(T.astype('<u4').ravel(),5125,'SCALAR',34963)
 doc={'asset':{'version':'2.0','generator':'Animake independent spatial cage'},'scene':0,
 'scenes':[{'nodes':[0,1]}],'nodes':[{'name':'Face','mesh':0},{'name':'Head','translation':[0,1.446,-.006]}],
 'meshes':[{'name':'Face','primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'material':0}]}],
 'materials':[{'name':'NeutralSkin','pbrMetallicRoughness':{'baseColorFactor':[.72,.47,.36,1],'metallicFactor':0,'roughnessFactor':.88},'doubleSided':True}],
 'buffers':[{'byteLength':len(B)}],'bufferViews':bv,'accessors':acc}
 j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4);B.extend(b'\0'*((-len(B))%4))
 (D/name).write_bytes(struct.pack('<III',0x46546c67,2,12+8+len(j)+8+len(B))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(B),0x004e4942)+B)
pack('candidate.glb',world,ns,T)
print('candidate GLB SHA',sha(D/'candidate.glb'))
