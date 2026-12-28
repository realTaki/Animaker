"""Actual source-observed almond apertures cut only inside the original
native face template core. Outer main shell and common eye collar are a single
physical retained surface, not overlapping copies. Local inner chart variants
may change aperture topology; common physical collar IDs remain protected.
"""
from pathlib import Path
import sys,collections,hashlib,json,argparse
import numpy as np
D=Path(__file__).resolve().parent;parent=D.parent
sys.path.insert(0,str(parent.parents[1]/'base/qa'))
from strict_crossing_gate import exact,cross_exact
sys.path.insert(0,'/home/ubuntu/animaker-migration62/consolidated-role-worktree/tasks/willow/studies/semantic-face-patch')
from planar_surface_cut import area,cross,key,clip,ccwpoly,arrangement,triangulate
ap=argparse.ArgumentParser();ap.add_argument('--fit',choices=['manual','hrnet']);args=ap.parse_args();prefix='fit-'+args.fit+'-' if args.fit else '';carrier=D/('fit-'+args.fit+'.npz' if args.fit else 'front.npz');z=np.load(carrier);P=z['P'];F=z['F'];region=z['region'];Q=list(P);shell=[];core=[];eye=[[],[]];oldchanged=[];allRetained=[]
def bez(a,b,c,d,n=18):
 t=np.linspace(0,1,n);return np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]@np.array([a,b,c,d])
# Source approximate actual white/iris silhouette f0, using left/right average
# (the recorded source is slightly rolled). Wider than M5 inner white
# aperture, original target, not a third-party or reference-projected texture.
UP=z['upperControls'] if args.fit else np.array([[.085,.342],[.145,.416],[.260,.424],[.313,.374]]);LO=z['lowerControls'] if args.fit else np.array([[.313,.374],[.263,.283],[.151,.249],[.085,.342]])
u=bez(*UP);l=bez(*LO)
poly=ccwpoly(np.vstack((u[:-1],l[:-1])))*264;polys=[poly,ccwpoly(poly*[-1,1])]
for p in polys:assert min(cross(b-a,c-b)for a,b,c in zip(p,np.roll(p,-1,0),np.roll(p,-2,0)))>0
newmap={};parentMax=0.;areaCut=0.;actualAreaT=0.
def get(p,t,T):
 global parentMax
 for k,v in enumerate(T):
  if np.linalg.norm(v-p)<1e-7:return int(t[k])
 a,b,c=T;w=np.linalg.solve(np.stack((b-a,c-a),axis=1),p-a);xyz=np.r_[p/264,P[t[0],2]+w[0]*(P[t[1],2]-P[t[0],2])+w[1]*(P[t[2],2]-P[t[0],2])]
 k=key(p)
 if k in newmap:
  i=newmap[k];err=np.linalg.norm(Q[i]-xyz);parentMax=max(parentMax,err);assert err<1e-7;return i
 i=len(Q);Q.append(xyz);newmap[k]=i;return i
for j,t in enumerate(F):
 T=P[t,:2]*264;assert area(T)>0;sel=-1
 for k,p in enumerate(polys):
  if np.any(T.max(0)<p.min(0)) or np.any(T.min(0)>p.max(0)):continue
  hit=clip(T,p)
  if len(hit)>=3 and area(hit)>1e-7:
   assert sel==-1;sel=k;H=hit
 if sel<0:
  (core if region[j]=='eye.core' else shell).append(t.tolist());allRetained.append(j);continue
 # Strong physical collar contract. An aperture escaping the allowed inner
 # semantic region is invalid rather than clipping the protected seam.
 if region[j]!='eye.core':raise ValueError(f'Actual aperture touched protected {region[j]} face {j}')
 oldchanged.append(j);areaCut+=area(H);actualAreaT+=area(T)
 keep=[q for p in arrangement(T,H)for q in triangulate(p)];sub=triangulate(H)
 assert abs(sum(area(v)for v in keep+sub)-area(T))<1e-5
 for q in keep:core.append([get(p,t,T)for p in q])
 for q in sub:eye[sel].append([get(p,t,T)for p in q])
Q=np.asarray(Q);S=np.asarray(shell,int);C=np.asarray(core,int);E=[np.asarray(f,int)for f in eye]
def ed(f):
 e=collections.defaultdict(list)
 for t in f:
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((a,b)))].append((a,b))
 return e
def boundaries(F):
 e=ed(F);bad=[x for x,l in e.items()if len(l)>2 or len(l)==2 and l[0]!=l[1][::-1]];edges=set(x for x,l in e.items()if len(l)==1);adj=collections.defaultdict(list)
 for a,b in edges:adj[a].append(b);adj[b].append(a)
 assert all(len(v)==2 for v in adj.values())
 loops=[]
 while edges:
  a,b=edges.pop();loop=[a,b]
  while loop[-1]!=loop[0]:
   x=loop[-1];y=next(v for v in adj[x]if v!=loop[-2]);edges.remove(tuple(sorted((x,y))));loop.append(y)
  loops.append(loop[:-1])
 return bad,loops
sb,sl=boundaries(S);cb,cl=boundaries(C);assert not sb and not cb and len(sl)==2 and len(cl)==3
shared=[x for x in sl if any(set(x)==set(y)for y in cl)];assert len(shared)==1;shared=shared[0]
basecore=F[region=='eye.core'];bb,bl=boundaries(basecore);assert not bb and len(bl)==1 and set(shared)==set(bl[0])
rim=[];inset=[]
for k,f in enumerate(E):
 bad,ll=boundaries(f);assert not bad and len(ll)==1;ll=ll[0];rim.append(ll)
 assert any(set(ll)==set(loop)for loop in cl)
 p=Q[ll,:2];v=np.roll(p,-1,axis=0)-p;v2=(v*v).sum(1);ix=np.setdiff1d(np.unique(f),ll);assert not np.intersect1d(ix,np.unique(np.vstack((S,C)))).size
 x=Q[ix,:2];d=x[:,None,:]-p[None,:,:];t=np.clip((d*v).sum(2)/v2[None,:],0,1);depth=np.linalg.norm(d-t[:,:,None]*v,axis=2).min(1)
 g=np.clip(depth/.045,0,1);delta=.0028*g*g*g*(10+g*(-15+6*g));Q[ix,2]-=delta;inset.append(float(delta.max(initial=0)))
Q=Q.astype('float32').astype(float);whole=np.vstack([S,C,*E]);bad,loops=boundaries(whole);assert not bad and len(loops)==1 and len(loops[0])==56
t=Q[whole];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);a=np.linalg.norm(n,axis=1);assert (a>1e-12).all()and(n[:,2]>0).all()
crossings=exact(Q,whole,np.ones(len(whole),bool));separate=[len(cross_exact(Q,np.vstack((S,C)),Q,f))for f in E]
assert not len(crossings) and not sum(separate) and abs(areaCut-2*area(poly))<1e-4
assert np.array_equal(Q[np.unique(S)],P[np.unique(S)])
assert np.array_equal(S,F[region!='eye.core'])
r={'scope':'One original front skin common collar plus independent source Manju wide inner eye module. 3D aperture cut only on parent eye core, shared collar and outer shell exact, no HJT geometry copied.','sourceCropSha256':hashlib.sha256((parent/'source/crop-f000.png').read_bytes()).hexdigest(),'originalCarrierSha256':hashlib.sha256(carrier.read_bytes()).hexdigest(),'oldRetainedTriangles':len(allRetained),'oldCutInnerTriangles':len(oldchanged),'protectedOuterAndCollarTriangles':len(S),'sharedCommonRimVertices':len(shared),'sharedRimPositionsExactlyEqual':True,'protectedOuterPositionCount':len(np.unique(S)),'eyeRimVertices':list(map(len,rim)),'actualApertureAreaPx2':areaCut,'requestedApertureAreaPx2':2*area(poly),'trueParentRimCoincidenceMaxH':parentMax,'usedWeldedV':len(np.unique(whole)),'totalTriangles':len(whole),'primitivesT':[len(S),len(C),len(E[0]),len(E[1])],'combinedBoundaryLoops':list(map(len,loops)),'wrongWindingOrNonmanifold':len(bad),'newDegenerate':int((a<=1e-12).sum()),'frontProjectedFlips':int((n[:,2]<=0).sum()),'strictSelf':len(crossings),'strictSkinOptic':separate,'maxPhysicalOpticalInsetH':inset,'sourceLocalShapeControls':{'upperBezier':UP.tolist(),'lowerBezier':LO.tolist()}}
print(json.dumps(r,indent=2));(D/(prefix+'aperture-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');np.savez_compressed(D/(prefix+'aperture.npz'),P=Q,S=S,C=C,E0=E[0],E1=E[1],common=np.asarray(shared),rim0=rim[0],rim1=rim[1],upper=u,lower=l)
