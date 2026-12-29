"""Actual donor native socket disk and measured Manju aperture adaptation.
Source observed eye polygons and approximate common camera, no hidden source
geometry. Compact graph solution fixes exact native rim and outside supports."""
import numpy as np
from collections import defaultdict,deque
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import PchipInterpolator
def cycle(edges):
 nxt={int(a):int(b)for a,b in edges};assert len(nxt)==len(edges)
 a=min(nxt);out=[a];b=nxt[a]
 while b!=a:out.append(b);b=nxt[b]
 assert len(out)==len(edges);return np.array(out,int)
def disk_boundary(faces):
 ed=defaultdict(list)
 for x in faces:
  for a,b in zip(x,np.roll(x,-1)):ed[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 return cycle([z[0]for z in ed.values()if len(z)==1])
def make_disks(P,F,main_ids):
 fs={int(i):np.array(F[i],int)for i in main_ids};remain=set(fs)
 graph=defaultdict(set)
 for f in fs.values():
  for a,b in zip(f,np.roll(f,-1)):graph[int(a)].add(int(b));graph[int(b)].add(int(a))
 seed0=43;seed1=int(cKDTree(P).query(P[seed0]*[-1,1,1])[1]);eyes=[]
 for side,seed in [('L',seed0),('R',seed1)]:
  dist={seed:0};q=deque([seed])
  while q:
   u=q.popleft()
   if dist[u]>=6:continue
   for v in graph[u]:
    if v not in dist:dist[v]=dist[u]+1;q.append(v)
  sel={i for i,f in fs.items()if all(dist.get(int(v),999)<=6 for v in f)}
  rim=disk_boundary([fs[i]for i in sorted(sel)])
  assert len(sel)==56 and len(rim)==24 and remain.issuperset(sel),(side,len(sel),len(rim))
  remain-=sel;eyes.append(dict(side=side,seed=seed,faceIDs=sorted(sel),rim=rim))
 g=defaultdict(set)
 for i in remain:
  f=fs[i]
  for a,b in zip(f,np.roll(f,-1)):g[int(a)].add(int(b));g[int(b)].add(int(a))
 return eyes,remain,g
def ray_polygon(center,poly,theta):
 ray=np.array([np.cos(theta),np.sin(theta)]);A=poly;B=np.roll(poly,-1,axis=0);v=B-A
 cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
 den=cross(ray,v);r=np.divide(cross(A-center,v),den,out=np.full(len(A),-1.),where=abs(den)>1e-12)
 t=np.divide(cross(A-center,ray),den,out=np.full(len(A),-1.),where=abs(den)>1e-12)
 ok=(r>=0)&(t>=-1e-7)&(t<=1+1e-7)
 assert ok.any();return center+ray*max(r[ok])
def target_rim(rest,rim,poly,depth):
 q=rest[rim,:2];c=q.mean(0);target_center=poly.mean(0)
 # Ordered native rim topology. Anchor rotation at actual native innermost
 # corner, distribute actual measured aperture in source polar order.
 side=np.sign(target_center[0]);start=int(np.argmin(np.abs(q[:,0])))
 angle=np.arctan2(q[:,1]-c[1],q[:,0]-c[0])
 a=np.roll(angle,-start);step=np.angle(np.exp(1j*(np.roll(a,-1)-a)));signed=1 if step.sum()>0 else -1
 # Preserve monotone cyclic true source contour without jagged native
 # projected arc reversals. Opposite original mesh ring directions retained.
 # Retain original native cyclic angular density; only tiny reversals
 # receive a floor so the target source polygon remains simple.
 steps=np.maximum(signed*step,.055)
 seq=a[0]+signed*2*np.pi*np.r_[0,np.cumsum(steps[:-1])]/steps.sum()
 xy=np.array([ray_polygon(target_center,poly,t)for t in seq]);xy=np.roll(xy,start,axis=0)
 z=depth(xy[:,0],xy[:,1]);return np.c_[xy,z]
def harmonic(P,graph,rim_targets,depth=3):
 dist={int(v):0 for v in rim_targets};q=deque(dist)
 while q:
  v=q.popleft()
  if dist[v]>=depth:continue
  for n in graph[v]:
   if n not in dist:dist[n]=dist[v]+1;q.append(n)
 free=sorted(v for v,d in dist.items()if 0<d<depth);lookup={v:i for i,v in enumerate(free)}
 A=lil_matrix((len(free),len(free)));b=np.zeros((len(free),3))
 for v,i in lookup.items():
  for n in graph[v]:
   w=1/max(np.linalg.norm(P[v]-P[n]),.001)
   A[i,i]+=w
   if n in lookup:A[i,lookup[n]]-=w
   elif n in rim_targets:b[i]+=w*rim_targets[n]
 out=np.zeros_like(P)
 for v,d in rim_targets.items():out[v]=d
 if free:out[np.array(free)]=spsolve(A.tocsr(),b)
 return out,{'fixedRimVertices':len(rim_targets),'freeCarrierVertices':len(free),'maxMoveMM':float(np.max(np.linalg.norm(out,axis=1))*1000)}
def eye_warp(p,rim,smile=False):
 """Authored geometric near-closure (not captured expression reference)."""
 x=p[:,0];y=p[:,1];u=(x-rim[:,0].min())/np.ptp(rim[:,0]);side=np.sign(rim[:,0].mean());out=p.copy()
 # Typical lower closure line; smile raises the middle with gentle curvature.
 center=(rim[:,1].min()+rim[:,1].max())/2
 line=center+(-.004 if not smile else .003)+(.0018*(u-.5)*side)+(.0035 if smile else -.0025)*np.sin(np.pi*u)
 out[:,1]=line+.035*(y-center);return out
def expression_rim(q,smile=False):return eye_warp(q,q,smile)
def optic_patch(rim,depth,rings=5):
 # Physical disk mapped exactly to same source-derived rim, slightly convex
 # interior. Faces orient same as removed donor disk.
 n=len(rim);c=rim.mean(0);cx,cy=c[:2];P=[];F=[];bulge=np.clip(np.ptp(rim[:,1])/.028,.035,1.)
 for k in range(rings):
  t=1-k/rings;xy=c[:2]+t*(rim[:,:2]-c[:2]);z=t*rim[:,2]+(1-t)*depth(np.array([cx]),np.array([cy]))[0]+.0010*(1-t*t)*t*bulge-.0012*np.sin(np.pi*t)*bulge
  P.extend(np.c_[xy,z])
 for k in range(rings-1):
  for j in range(n):
   a=k*n+j;b=k*n+(j+1)%n;c0=(k+1)*n+j;d=(k+1)*n+(j+1)%n
   F.extend([[a,b,c0],[b,d,c0]])
 cidx=len(P);P.append([cx,cy,depth(np.array([cx]),np.array([cy]))[0]+.0007*bulge])
 for j in range(n):F.append([(rings-1)*n+j,(rings-1)*n+(j+1)%n,cidx])
 return np.array(P),np.array(F,int)
def front_depth(P,F,xy):
 tri=P[F];A=tri[:,0,:2];u=tri[:,1,:2]-A;v=tri[:,2,:2]-A;d=u[:,0]*v[:,1]-u[:,1]*v[:,0];out=[]
 for q in xy:
  a=q-A;m=np.divide(a[:,0]*v[:,1]-a[:,1]*v[:,0],d,out=np.full(len(d),-9.),where=abs(d)>1e-12);n=np.divide(u[:,0]*a[:,1]-u[:,1]*a[:,0],d,out=np.full(len(d),-9.),where=abs(d)>1e-12)
  ok=(m>=-1e-6)&(n>=-1e-6)&(m+n<=1+1e-6)
  z=tri[:,0,2]+m*(tri[:,1,2]-tri[:,0,2])+n*(tri[:,2,2]-tri[:,0,2])
  out.append(float(z[ok].max())if ok.any()else np.nan)
 return np.array(out)
def upper_lash(rim,skinP,skinF,which):
 # Ordered actual rim arc upper half by graph; choose upper arc between inner
 # and outer endpoints, generate tapered independent pigment ribbon.
 x=rim[:,0];inn=int(np.argmin(abs(x)));out=int(np.argmax(abs(x)));n=len(x)
 a=[inn];i=inn
 while i!=out:i=(i+1)%n;a.append(i)
 b=[inn];i=inn
 while i!=out:i=(i-1)%n;b.append(i)
 use=np.array(a if np.mean(rim[a,1])>=np.mean(rim[b,1])else b)
 q=rim[use];u=np.linspace(0,1,len(q));v=q.copy();v[:,1]+=.0016+.0026*np.sin(np.pi*u)**.65+.0007*u
 sign=np.sign(x.mean());v[:,0]+=sign*.0018*u**3;v[-1,0]+=sign*.0041;v[-1,1]+=.0004
 z=front_depth(skinP,skinF,v[:,:2]);v[:,2]=np.maximum(v[:,2]+.00065,np.where(np.isfinite(z),z+.00065,v[:,2]+.00065))
 q=q.copy();q[:,2]+=.00045
 P=np.r_[q,v];F=[]
 for i in range(len(q)-1):F.extend([[i,i+1,len(q)+i],[i+1,len(q)+i+1,len(q)+i]])
 return P,np.array(F,int),use

def clip_convex(poly,clip):
 """2D convex triangle clipping, CCW clip orientation."""
 c=np.asarray(clip,float)
 if np.cross(c[1]-c[0],c[2]-c[0])<0:c=c[::-1]
 p=np.asarray(poly,float)
 for a,b in zip(c,np.roll(c,-1,axis=0)):
  if len(p)<3:return np.empty((0,2))
  ed=b-a;out=[]
  val=lambda x:float(ed[0]*(x[1]-a[1])-ed[1]*(x[0]-a[0]))
  for u,v in zip(p,np.roll(p,-1,axis=0)):
   x,y=val(u),val(v);ina=x>=-1e-12;inb=y>=-1e-12
   if ina:out.append(u)
   if ina!=inb:out.append(u+(v-u)*x/(x-y))
  p=np.asarray(out)
 return p
def physical_liner(rim,skinP,skinF,which):
 """Actual measured upper-lid band clipped against visible parent skin
 triangles. Retain barycentric supports for every native pose; no image
 decal/crossfade, no hidden faces included from double-valued chart."""
 lp,li,upper=upper_lash(rim,skinP,skinF,which);bands=lp[li][:,:,:2]
 P=[];F=[];parents=[];bary=[];area=0.;target=sum(abs(np.linalg.det((b[1:]-b[0]).T))*.5 for b in bands)
 T=skinP[skinF];xy=T[:,:,:2];normal=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);lo=xy.min(1);hi=xy.max(1)
 for band in bands:
  if abs(np.linalg.det((band[1:]-band[0]).T))<1e-12:continue
  p0=band.min(0);p1=band.max(0)
  possible=np.flatnonzero((normal[:,2]>1e-11)&(T[:,:,2].mean(1)>.035)&np.all(hi>=p0,axis=1)&np.all(lo<=p1,axis=1))
  for i in possible:
   cut=clip_convex(xy[i],band)
   if len(cut)<3:continue
   # remove exact consecutive duplicates generated by coincident boundary.
   keep=[0]+[j for j in range(1,len(cut))if np.linalg.norm(cut[j]-cut[j-1])>1e-9];cut=cut[keep]
   if len(cut)>2 and np.linalg.norm(cut[0]-cut[-1])<1e-9:cut=cut[:-1]
   if len(cut)<3:continue
   A=(xy[i,1:]-xy[i,0]).T
   if abs(np.linalg.det(A))<1e-12:continue
   uv=(np.linalg.inv(A)@(cut-xy[i,0]).T).T;bar=np.c_[1-uv.sum(1),uv]
   p=bar@T[i];mid=p.mean(0);front=front_depth(skinP,skinF,mid[None,:2])[0]
   if not np.isfinite(front)or front-mid[2]>.00045:continue
   for j in range(1,len(cut)-1):
    a,b,c=p[[0,j,j+1]];n=np.cross(b-a,c-a)
    if np.linalg.norm(n)<1e-10:continue
    ids=[0,j,j+1]if n[2]>0 else [0,j+1,j];start=len(P)
    pp=p[ids].copy();pp[:,2]+=.00048;P.extend(pp);F.append([start,start+1,start+2]);parents.extend([skinF[i].tolist()]*3);bary.extend(bar[ids]);area+=abs(n[2])*.5
 assert F,'no actual visible liner support'
 return np.asarray(P),np.asarray(F,int),np.asarray(parents,int),np.asarray(bary,float),upper,{'supportedProjectedAreaMm2':area*1e6,'desiredProjectedAreaMm2':target*1e6,'fraction':area/target}
