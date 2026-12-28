"""One source-observed fixed anatomical aperture cut on the immutable M5 carrier.
Actual triangle-local clipping, retained skin geometry unchanged outside cut.
Optical shallow patch has a shared exact 3D rim; no separate eyeball or camera
conditioned position. No old rig or claimed full character art."""
from pathlib import Path
import sys,json,collections,hashlib
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'base/qa'))
from strict_crossing_gate import exact,cross_exact
sys.path.insert(0,'/workspace/animaker-willow-hair62/scratch/willow/studies/semantic-face-patch')
from planar_surface_cut import area,cross,key,clip,ccwpoly,arrangement,triangulate
z=np.load(D/'m5-carrier.npz');P=z['P'];F=z['F'];Q=list(P);skin=[];eye=[[],[]];oldchanged=[]
# Source symmetric average of actually observed front eye aperture f0 after fixed crown alignment.
# Original illustrated shape, not exact calibrated 3D coordinates. Pink connected colour
# component mean yields x=.17286 H, y=.33058 H, front actual area 493/495 px.
def bez(a,b,c,d):
 t=np.linspace(0,1,16)
 return np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]@np.array([a,b,c,d])
u=bez([.087,.342],[.145,.410],[.247,.414],[.290,.373])
l=bez([.290,.373],[.244,.275],[.144,.254],[.087,.342]);poly=ccwpoly(np.vstack((u[:-1],l[:-1])))*264
polys=[poly,ccwpoly(poly*[-1,1])]
for p in polys:assert min(cross(b-a,c-b)for a,b,c in zip(p,np.roll(p,-1,0),np.roll(p,-2,0)))>0
newmap={};parentMax=0.;areaOld=0.;areaCut=0.;sameOutside=0
# Match vertices at the true parent facet boundary, in common front chart
# pixel coordinates. Deduplicate only cut-generated chart points with actual
# physically matching depth (front is single-valued in this local domain).
def get(p,t,T):
 global parentMax
 for k,v in enumerate(T):
  if np.linalg.norm(v-p)<1e-7:return int(t[k])
 a,b,c=T; w=np.linalg.solve(np.stack((b-a,c-a),axis=1),p-a)
 xyz=np.r_[p/264,P[t[0],2]+w[0]*(P[t[1],2]-P[t[0],2])+w[1]*(P[t[2],2]-P[t[0],2])]
 k=key(p)
 if k in newmap:
  i=newmap[k];err=np.linalg.norm(Q[i]-xyz);parentMax=max(parentMax,err);assert err<1e-7
  return i
 i=len(Q);Q.append(xyz);newmap[k]=i;return i
for j,t in enumerate(F):
 pp=P[t];T=pp[:,:2]*264;selected=-1
 # Do not cut the rear or edge-on surface; actual positive-Z local front chart.
 if area(T)>1e-7 and pp[:,2].min()>.04:
  for k,poly in enumerate(polys):
   if np.any(T.max(0)<poly.min(0)) or np.any(T.min(0)>poly.max(0)):continue
   hit=clip(T,poly)
   if len(hit)>=3 and area(hit)>1e-7:
    assert selected==-1
    selected=k;Qhit=hit
 if selected<0:
  skin.append(t.tolist());sameOutside+=1;continue
 oldchanged.append(j);areaOld+=area(T);areaCut+=area(Qhit)
 retained=arrangement(T,Qhit);tris=[r for p in retained for r in triangulate(p)]
 ot=triangulate(Qhit)
 assert abs(sum(area(q)for q in tris+ot)-area(T))<1e-5
 for q in tris:skin.append([get(p,t,T)for p in q])
 for q in ot:eye[selected].append([get(p,t,T)for p in q])
Q=np.asarray(Q);S=np.asarray(skin,int);E=[np.asarray(f,int)for f in eye]
def ed(f):
 e=collections.defaultdict(list)
 for t in f:
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((a,b)))].append((a,b))
 return e
def boundaries(F):
 e=ed(F);bad=[x for x,l in e.items() if len(l)>2 or (len(l)==2 and l[0]!=l[1][::-1])];edges=set(x for x,l in e.items()if len(l)==1)
 adj=collections.defaultdict(list)
 for a,b in edges:adj[a].append(b);adj[b].append(a)
 assert all(len(v)==2 for v in adj.values())
 loops=[]
 while edges:
  a,b=edges.pop();loop=[a,b]
  while loop[-1]!=loop[0]:
   x=loop[-1];y=next(v for v in adj[x]if v!=loop[-2])
   edges.remove(tuple(sorted((x,y))));loop.append(y)
  loops.append(loop[:-1])
 return bad,loops
sb,sl=boundaries(S);assert not sb and len(sl)==3
rim=[];opticalMax=[]
# Physical C2 central inset, rim fixed exactly; all 2D topology fixed.
for k,f in enumerate(E):
 bad,ll=boundaries(f);assert not bad and len(ll)==1;ll=ll[0];rim.append(ll)
 assert any(set(ll)==set(loop)for loop in sl)
 p=Q[ll,:2];v=np.roll(p,-1,axis=0)-p;v2=(v*v).sum(1);ix=np.setdiff1d(np.unique(f),ll);assert not np.intersect1d(ix,np.unique(S)).size
 x=Q[ix,:2];d=x[:,None,:]-p[None,:,:];t=np.clip((d*v).sum(2)/v2[None,:],0,1);depth=np.linalg.norm(d-t[:,:,None]*v,axis=2).min(1)
 g=np.clip(depth/.045,0,1);delta=.0032*g*g*g*(10+g*(-15+6*g))
 Q[ix,2]-=delta;opticalMax.append(float(delta.max(initial=0)))
Q=Q.astype('float32').astype(float);allf=np.vstack([S,*E]);bad,loops=boundaries(allf);assert not bad and len(loops)==1 and len(loops[0])==62
T=Q[allf];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);a=np.linalg.norm(n,axis=1);assert (a>1e-12).all()
crossings=exact(Q,allf,np.ones(len(allf),bool))
# True cross-primitive exact check includes separate index space; shared coincident
# rim tangencies are expected, strict internal intersections must be absent.
separate=[len(cross_exact(Q,S,Q,f))for f in E]
r={'scope':'M5 fixed source-observed anatomical bilateral almond apertures; exact parent-facet cut, shallow physical optical seating; no rig or artist acceptance. No per-camera geometry.','sourceImageSha256':hashlib.sha256((D/'source/crop-f000.png').read_bytes()).hexdigest(),'baseCarrierSha256':hashlib.sha256((D/'m5-carrier.npz').read_bytes()).hexdigest(),'fixedOriginalTriangles':sameOutside,'cutOriginalTriangles':len(oldchanged),'cutProjectedAreaPx2':areaCut,'requestedAreaPx2':2*area(poly),'seamParentCoincidenceMaxH':parentMax,'usedWeldedVertices':len(np.unique(allf)),'triangles':len(allf),'skinTriangles':len(S),'opticTriangles':[len(f)for f in E],'skinBoundaryLoops':sorted(map(len,sl)),'opticRimLengths':list(map(len,rim)),'combinedBoundaryLoops':list(map(len,loops)),'nonmanifoldOrWrongWinding':len(bad),'newDegenerate':int((a<=1e-12).sum()),'strictGlobal':len(crossings),'strictBetweenSkinAndOptic':separate,'maxOpticalCentralInsetH':opticalMax}
print(json.dumps(r,indent=2),flush=True)
assert len(crossings)==0 and sum(separate)==0 and abs(areaCut-2*area(poly))<1e-4
np.savez_compressed(D/'m5-aperture.npz',P=Q,S=S,E0=E[0],E1=E[1],rim0=rim[0],rim1=rim[1],polygon=poly/264)
(D/'m5-aperture-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
