#!/usr/bin/env python3
"""Actual independent ear pinnae attached by cut boundary on the original
continuous carrier; modest physical mouth opening; restrained surface brows.
All prior optical physical P/N/I/UV immutable. No source asset mesh use.
"""
from pathlib import Path
import os
import json,hashlib,sys
from collections import defaultdict
import numpy as np
from scipy.interpolate import PchipInterpolator
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ['ANIMAKE_WILLOW_STUDY_DIR']) if 'ANIMAKE_WILLOW_STUDY_DIR' in os.environ else BASE/'dist/face-semantic-study';sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
from planar_surface_cut import cross,area,inside,clip,on_segment,ccwpoly,arrangement,triangulate
S=.414/350;src='continuous-eye-optics';out='continuous-face-features'
parts=json.loads((D/(src+'-mesh.json')).read_text());oldp=parts[0];P=np.asarray(oldp['P'],np.float32).astype(float);N=np.asarray(oldp['N'],np.float32).astype(float);F=np.asarray(oldp['F'],int)
def front(P):return np.c_[140+P[:,0]/S,175-(P[:,1]-1.615)/S]
def profile(P):return np.c_[P[:,2]/S,175-(P[:,1]-1.615)/S]
def normals(P,F):
 n=np.zeros_like(P);q=P[F];a=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for c in range(3):np.add.at(n,F[:,c],a)
 l=np.linalg.norm(n,axis=1);assert np.all(l>1e-15);return n/l[:,None]
def edge_map(F):
 e=defaultdict(list)
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):e[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 assert all(len(z)<=2 and (len(z)!=2 or z[0]==z[1][::-1])for z in e.values())
 return e
def part(name,P,F,N,mat):
 return {'name':name,'P':np.asarray(P,np.float32).tolist(),'N':np.asarray(N,np.float32).tolist(),'F':np.asarray(F,int).tolist(),'faces':np.asarray(F,int).tolist(),'material':mat}
def compact(name,P,F,N,mat):
 A=np.asarray(F,int);ids=np.unique(A);mp={int(i):j for j,i in enumerate(ids)}
 return part(name,P[ids],[[mp[int(a)]for a in t]for t in A],N[ids],mat)
# Root opening is authored as side-plane ellipse within real D-shaped ear,
# not as its outer silhouette or a cloned commercial ear. True attached skin
# patch extends to the actual observed positive/negative pinna envelope.
angles=np.linspace(0,2*np.pi,16,endpoint=False);rq=np.array([-7.,209.])+np.c_[8.5*np.cos(angles),18*np.sin(angles)]
M=np.array([(128.5,245.5),(133,244.7),(140,244.5),(147,244.7),(151.5,245.5),(147,247.0),(140,247.8),(133,247.0)])
cutters=[('R',1,profile,rq),('L',-1,profile,rq),('M',0,front,M)]
pool={};gp=P.tolist();gn=N.tolist();keep=[];removed=[[],[],[]];totalcut={}
for i,tri in enumerate(F):
 hits=[]
 for j,(name,side,project,poly) in enumerate(cutters):
  T=project(P[tri]);sg=area(T)
  if side==0:
   if sg>=-1e-5 or P[tri,2].mean()<.035:continue
  elif sg*side<=1e-5 or P[tri,0].mean()*side<.045:continue
  if np.any(T.max(0)<poly.min(0))or np.any(T.min(0)>poly.max(0)):continue
  Q=clip(ccwpoly(T),ccwpoly(poly))
  if len(Q)>=3 and area(Q)>1e-7:hits.append((j,T,Q,sg))
 if not hits:keep.append(tri.tolist());continue
 assert len(hits)==1
 j,T,Q,sg=hits[0];totalcut[i]=j
 loops=arrangement(ccwpoly(T),Q);assert abs(area(Q)+sum(area(z)for z in loops)-abs(sg))<1e-5
 def lift(z):
  b=np.linalg.solve(np.vstack([T.T,np.ones(3)]),np.r_[z,1]);assert b.min()>-1e-7
  if b.max()>1-1e-8:return int(tri[np.argmax(b)])
  q=b@P[tri];n=b@N[tri];n/=np.linalg.norm(n);k=tuple(np.round(q,8))
  if k not in pool:pool[k]=len(gp);gp.append(q.tolist());gn.append(n.tolist())
  return pool[k]
 for p,target in [(Q,removed[j])]+[(z,keep)for z in loops]:
  for tr in triangulate(p):target.append([lift(v)for v in (tr if sg>0 else tr[::-1])])
gp=np.asarray(gp,np.float32).astype(float);gn=np.asarray(gn,np.float32).astype(float)
result=[compact('Original continuous skin with true eye, ear and mouth openings',gp,keep,gn,'skin'),*parts[1:7]]
# True roots at measured actual skin cuts, directed halfedge cycles.
def ordered_rim(A):
 b=[v[0]for v in edge_map(A).values()if len(v)==1];succ={int(a):int(c)for a,c in b}
 assert len(succ)==len(b);st=min(succ);r=[st]
 while succ[r[-1]]!=st:r.append(succ[r[-1]]);assert len(r)<=len(b)
 assert len(r)==len(b);return np.array(r)
# Hand-specified outer ear semantic rails from ORIGINAL Willow image
# observations (y varies a few px by AI camera; measured approximate x/z
# from top/back/lobe/tragus 0/+52/+96/180/-88/-50 observations). Ordered in
# physical side projection. The true x values are independent of source meshes.
outer=np.array([[-10.3,183,92.4],[-19,186,98],[-25,194,101],[-26,203,100.7],[-23,216,98],[-15,229,91],[-4,236,81],[3,235,79],[8,226,82],[8,214,87],[4,208,88],[4,196,89],[-1,188,90]],float);center=np.array([-7.,209.])
def theta(q):return np.arctan2((q[:,1]-center[1])/20,(q[:,0]-center[0])/12)
def radial(q):return np.linalg.norm((q[:,:2]-center)/[12,20],axis=1)
aa=theta(outer);ix=np.argsort(aa);aa=aa[ix];rad=radial(outer)[ix];xs=outer[ix,2];assert np.min(np.diff(aa))>1e-4
def periodic(v):
 return PchipInterpolator(np.r_[aa[-2:]-2*np.pi,aa,aa[:2]+2*np.pi],np.r_[v[-2:],v,v[:2]])
R=periodic(rad);X=periodic(xs)
reports=[]
# Uniform physical pinna with curved backside, helix ridge, inner antihelix
# and asymmetrical bowl. All source root joins exact. Cup is an actual concave
# surface, not flat image or thin one-sided leaf. Root skin open interior.
for j,side in enumerate([1,-1]):
 rid=ordered_rim(removed[j]);root=gp[rid];rootN=gn[rid];q=profile(root);ang=theta(q);rr=R(ang);outerYZ=center+np.c_[np.cos(ang)*12,np.sin(ang)*20]*rr[:,None]
 ox=X(ang);rx=side*root[:,0]/S
 # For interpolation in actual world coordinates, keep the inferred rim
 # farther out than the actual skin attachment. Do not touch other regions.
 def world(yz,x):return np.c_[side*x*S,1.615+(175-yz[:,1])*S,yz[:,0]*S]
 n=len(rid);rows=[root,world(.35*q+.65*outerYZ,.45*rx+.55*ox),
   world(outerYZ,ox),world(center+.92*(outerYZ-center),ox+.55),
   world(center+.72*(outerYZ-center),.56*ox+.44*90.0-1.65),
   world(center+.40*(outerYZ-center),87.6+1.65*np.cos(ang+.7)+1.1*np.sin(ang*2))]
 pts=np.vstack(rows+[world(np.array([[-5.5,210.0]]),np.array([87.2]))]);ap=len(pts)-1;fs=[]
 for k in range(len(rows)-1):
  for i in range(n):
   a=k*n+i;b=k*n+(i+1)%n;c=(k+1)*n+(i+1)%n;d=(k+1)*n+i;fs.extend([[a,b,c],[a,c,d]])
 for i in range(n):fs.append([(len(rows)-1)*n+i,(len(rows)-1)*n+(i+1)%n,ap])
 fs=np.asarray(fs,int);ps=np.asarray(pts,np.float32).astype(float);ns=normals(ps,fs);ns[:n]=rootN
 bd=[z[0]for z in edge_map(fs).values()if len(z)==1];assert len(bd)==n
 # Actual outer root ring curvature needs visual judgment and physical test.
 result.append(part(('R'if side>0 else 'L')+' actual attached pinna, helix and concha',ps,fs,ns,'ear'))
 reports.append({'side':side,'rootEdges':n,'V':len(ps),'T':len(fs),'outerRailControlCount':len(outer),'maxLateralMm':float(np.max(np.abs(ps[:,0]))*1000),'tipAndRootObservedFrameCount':6})
# Tiny physically recessed mouth cavity; same shell opening ring, no big
# lip volume. Shape based on narrow source smile in f0. Actual inner cavity
# hidden side remains a closed topological patch joined to skin.
rid=ordered_rim(removed[2]);root=gp[rid];nr=len(rid);xy=front(root);c=xy.mean(0);innerxy=c+.77*(xy-c);inner=root.copy();inner[:,0]=(innerxy[:,0]-140)*S;inner[:,1]=1.615+(175-innerxy[:,1])*S;inner[:,2]-=.00065
pcenter=inner.mean(0);pcenter[2]-=.00085;mp=np.vstack([root,inner,pcenter]);mf=[]
for i in range(nr):
 a=i;b=(i+1)%nr;u=nr+i;v=nr+(i+1)%nr;mf.extend([[a,b,v],[a,v,u]])
mf=np.asarray(mf+[[nr+i,nr+(i+1)%nr,2*nr]for i in range(nr)],int);mn=normals(mp,mf);mn[:nr]=gn[rid]
# The actual lip border is warm; actual recessed bounded inner pigment is
# a distinct physical surface. Exact shared material boundary.
result.append(compact('Actual shallow upper/lower lip rim',mp,mf[:2*nr],mn,'mouthRim'))
result.append(compact('Actual recessed mouth interior',mp,mf[2*nr:],mn,'mouth'))
# Fixed eyebrow and adjusted thin swept upper lash surfaces, supported by
# same original face facets. Shortened outer wing relative previous source
# front read so it does not draw a long horizontal side stripe.
B=np.array([(167,130),(174,128.3),(182,127.8),(190,129.2),(199,132.1),(207,137),(216.5,145.5)])
width=np.array([.12,.83,1.,.85,.66,.45,.08]);t=np.gradient(B,axis=0);t=t/np.linalg.norm(t,axis=1)[:,None];v=np.c_[-t[:,1],t[:,0]];BB=np.vstack([B+v*width[:,None],(B-v*width[:,None])[::-1]])
L=np.array([(163.5,176),(170,167),(180,163),(190,162.5),(200,164.5),(208.5,168),(214.5,166.8),(212,171),(218,175.8),(222.6,177.0),(218.1,180.0),(215,181.5),(211,188),(212.5,183),(210.7,179),(202.5,173),(194.5,170),(186.5,169.2),(178.5,170.5),(171.8,174.7),(168.5,181),(166,177.5)])
# Re-use original skin base (not eye cavity) for fixed local pigment placement.
base=json.loads((D/'continuous-base-local-c1-mesh.json').read_text())[0];bp=np.asarray(base['P'],np.float32).astype(float);bf=np.asarray(base['F'],int);bn=normals(bp,bf);bxy=front(bp)
def pigment(poly,name,mat,offset):
 dd=triangulate(ccwpoly(poly));OP=[];ON=[];OF=[];K={}
 for t in bf:
  T=bxy[t]
  if area(T)>=-1e-5 or bp[t,2].mean()<.035:continue
  if np.any(T.max(0)<poly.min(0))or np.any(T.min(0)>poly.max(0)):continue
  for dd1 in dd:
   Q=clip(ccwpoly(T),dd1)
   if len(Q)<3 or area(Q)<1e-5:continue
   for q in triangulate(Q):
    ids=[]
    for z in q[::-1]:
     w=np.linalg.solve(np.vstack([T.T,np.ones(3)]),np.r_[z,1]);p=w@bp[t];n=w@bn[t];n/=np.linalg.norm(n);p+=n*offset
     k=tuple(np.round(p,8))
     if k not in K:K[k]=len(OP);OP.append(p);ON.append(n)
     ids.append(K[k])
    if len(set(ids))==3:OF.append(ids)
 ap=np.asarray(OP,np.float32).astype(float);an=np.asarray(ON,float);af=np.asarray(OF,int);q=ap[af];l=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1);af=af[l>1e-12]
 return compact(name,ap,af,an,mat)
for side in [1,-1]:
 for p,name,mat,off in [(L,'corrected fixed upper lash','ink',.00032),(BB,'slender fixed eyebrow','brow',.00024)]:
  q=p.copy();q[:,0]=140+side*(q[:,0]-140);result.append(pigment(q,('R'if side>0 else 'L')+' '+name,mat,off))
def weld(parts):
 P=[];F=[];K={}
 for part in parts:
  ids=[]
  for p in np.asarray(part['P'],np.float32):
   k=tuple(p)
   if k not in K:K[k]=len(P);P.append(p.tolist())
   ids.append(K[k])
  F.extend([[ids[a]for a in tr]for tr in part['F']])
 return np.asarray(P,float),np.asarray(F,int)
wp,wf=weld(result[:-4]);edges=edge_map(wf);bound=[z[0]for z in edges.values()if len(z)==1];assert len(bound)==30,('whole physical neck only',len(bound))
strict=exact(wp,wf,np.ones(len(wf),bool));print('physical strict',len(strict),strict[:12])
w2,f2=weld(result);strict2=exact(w2,f2,np.ones(len(f2),bool));print('all strict incl pigment',len(strict2),strict2[:12])
r={'scope':'Actual continuous carrier with unchanged optics, original attached two pinnae, narrow actual mouth, restrained fixed brow pigment and shorter lateral lash. Original source approximate multi-camera observation; no artistic pass yet.',
'parentSha256':hashlib.sha256((D/(src+'.glb')).read_bytes()).hexdigest(),'exactOldOpticalParts':all(result[i]==parts[i]for i in range(1,7)),'oldSkinTrianglesExactUntouched':len(F)-len(totalcut),'oldSkinTrianglesCut':len(totalcut),
'ear':reports,'mouthRootEdges':nr,'physicalWeldedV':len(wp),'physicalT':len(wf),'physicalBoundaryEdges':len(bound),'strictPhysicalPairs':strict.tolist(),'strictAllIncludingPigmentPairs':strict2.tolist(),
'parts':[{'name':p['name'],'V':len(p['P']),'T':len(p['F']),'material':p['material']}for p in result]}
(D/(out+'-mesh.json')).write_text(json.dumps(result,indent=2)+'\n');(D/(out+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items()if 'Pairs'not in k})
