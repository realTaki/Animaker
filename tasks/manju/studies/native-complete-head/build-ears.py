"""Source-observed bilateral D-shaped ear socket/pinna derived on the actual
new rear side surface only. Cut local physically single-valued side charts,
keep true root rim positions and construct original continuous helix/concha/
antihelix/tragus shell. Not copied external topology, no pasted tube."""
from pathlib import Path
import sys,json,collections,hashlib,os
import numpy as np
D=Path(__file__).resolve().parent;O=Path(os.environ.get('ANIMA_COMPLETE_DIR',str(D)));ST=D.parent.parent;sys.path.insert(0,str(ST.parents[1]/'base/qa'));sys.path.insert(0,'/home/ubuntu/animaker-migration62/consolidated-role-worktree/tasks/willow/studies/semantic-face-patch')
from strict_crossing_gate import exact,cross_exact
from planar_surface_cut import area,key,clip,ccwpoly,arrangement,triangulate
d=np.load(O/'neck.npz');P=d['P'];S,C,E0,E1,R,K=[d[k]for k in ('S','C','E0','E1','R','K')];F0=np.vstack([S,C,E0,E1]);Q=P.tolist();ret=[];changed=[[],[]];newmap={};maxMatch=0.;cutareas=[0.,0.]
# actual Manju side source f86/176 ear visible approximately y=.21–.43H,
# z about -.11..+.015H. Root includes one shallow transition around ear.
yc=.323;zc=-.047;ry=.134;rz=.081;tilt=.016
theta=np.arange(36)*2*np.pi/36
yz=np.c_[yc+ry*np.sin(theta),zc+rz*np.cos(theta)+tilt*np.sin(theta)]
polys=[ccwpoly(yz*np.array([1,s]))*264 for s in (1,-1)]
def get(v,f,T,k):
 global maxMatch
 sign=(1,-1)[k]
 for j,p in enumerate(T):
  if np.linalg.norm(p-v)<1e-7:return int(f[j])
 a,b,c=T;w=np.linalg.solve(np.stack((b-a,c-a),axis=1),v-a);x=P[f[0],0]+w[0]*(P[f[1],0]-P[f[0],0])+w[1]*(P[f[2],0]-P[f[0],0]);xyz=np.array([x,v[0]/264,sign*v[1]/264]);key0=(k,key(v))
 if key0 in newmap:
  i=newmap[key0];err=np.linalg.norm(Q[i]-xyz);maxMatch=max(maxMatch,err);assert err<1e-7;return i
 i=len(Q);Q.append(xyz);newmap[key0]=i;return i
for j,f in enumerate(R):
 p=P[f];hit=False
 for k,s in enumerate((1,-1)):
  T=p[:,[1,2]]*np.array([1,s])*264
  if min(p[:,0]*s)<.10 or area(T)<=1e-7 or np.any(T.max(0)<polys[k].min(0))or np.any(T.min(0)>polys[k].max(0)):continue
  v=clip(T,polys[k])
  if len(v)<3 or area(v)<=1e-7:continue
  assert not hit;hit=True;keep=[q for a in arrangement(T,v)for q in triangulate(a)]
  assert abs(sum(area(q)for q in keep)+area(v)-area(T))<1e-5
  cutareas[k]+=area(v);changed[k].append(j)
  for q in keep:ret.append([get(x,f,T,k)for x in q])
 if not hit:ret.append(f.tolist())
for k in range(2):assert abs(cutareas[k]-area(polys[k]))<1e-4,(k,'incomplete/multiple actual side aperture',cutareas[k],area(polys[k]))
M=np.asarray(ret,int);Q=np.asarray(Q,float)
def edges(f):
 e=collections.defaultdict(list)
 for k,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 return e
F=np.vstack([F0,M,K]);e=edges(F);bad=[u for u,l in e.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]];assert not bad
bd=[l[0][1:]for u,l in e.items()if len(l)==1];adj={a:b for a,b in bd};assert len(adj)==len(bd);loops=[]
while adj:
 a=min(adj);loop=[a]
 while True:
  b=adj.pop(loop[-1])
  if b==a:break
  loop.append(b)
 loops.append(loop)
assert len(loops)==3
rims=[]
for s in (1,-1):
 v=[l for l in loops if np.min(Q[l,0]*s)>.10];assert len(v)==1;rims.append(v[0])
assert all(not np.any(np.asarray(l)<int(d['originalFrontCount']))for l in rims)
# Evaluate original uncut side surface at exact interior Y/Z, not a flat
# invented depth or lifted silhouette. Existing rear chart triangles chosen
# by physical outward projection and actual cut support.
parents=[]
for k,s in enumerate((1,-1)):
 f=R[np.asarray(changed[k])];p=P[f];xy=p[:,:,[1,2]]*np.array([1,s]);a=xy[:,0];b=xy[:,1]-a;c=xy[:,2]-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
 assert(det>0).all();parents.append((p,a,b,c,det))
def parentX(y,z,k):
 p,a,b,c,det=parents[k];s=(1,-1)[k];v=np.array([y,z*s])-a;u=(v[:,0]*c[:,1]-v[:,1]*c[:,0])/det;w=(b[:,0]*v[:,1]-b[:,1]*v[:,0])/det;ix=np.flatnonzero((u>=-1e-8)&(w>=-1e-8)&(u+w<=1+1e-8));assert len(ix)>0,(k,y,z)
 i=ix[0];return p[i,0,0]+u[i]*(p[i,1,0]-p[i,0,0])+w[i]*(p[i,2,0]-p[i,0,0])
def smooth(t):
 q=np.clip(t,0,1);return q*q*q*(10+q*(-15+6*q))
def rel(y,z):
 v=(y-yc)/ry;u=(z-zc-tilt*v)/rz;rho=np.sqrt(u*u+v*v);return u,v,rho
def sculpt(y,z):
 u,v,r=rel(y,z);t=smooth((1-r)/.38)
 # Broad curved pinna, raised outer roll and asymmetric inner C/tragus.
 # All features taper at exact root, no cap seam or separate floating line.
 broad=.035*t
 helix=.026*np.exp(-((r-.76)/.11)**2)*t
 concha=.017*np.exp(-((u-.18)/.43)**2-((v+.08)/.48)**2)*t
 inner=-.25+.30*(v+.06)**2
 anti=.014*np.exp(-((u-inner)/.115)**2)*np.exp(-(abs(v+.06)/.62)**6)*t
 trag=.011*np.exp(-((u-.48)/.18)**2-((v+.07)/.22)**2)*t
 lobe=.010*np.exp(-((u+.02)/.46)**2-((v+.71)/.24)**2)*t
 return broad+helix-concha+anti+trag+lobe
Q=Q.tolist();ears=[];earPolys=[]
for k,(s,ring)in enumerate(zip((1,-1),rims)):
 p=np.array([Q[i]for i in ring]);rows=[ring];faces=[];poly=[]
 # Scale in true YZ about anatomical concha. Keep actual rim order and
 # source-derived outer D support. High-value local curvature, few rings.
 for r in [.94,.85,.76,.64,.48,.30,.15]:
  row=[]
  for v in p:
   y=yc+r*(v[1]-yc);z=zc+r*(v[2]-zc);x=parentX(y,z,k)+s*sculpt(y,z)
   row.append(len(Q));Q.append([x,y,z])
  rows.append(row)
 mid=len(Q);Q.append([parentX(yc,zc,k)+s*sculpt(yc,zc),yc,zc])
 for a,b in zip(rows,rows[1:]):
  for j in range(len(a)):
   h=(j+1)%len(a);p=[a[j],b[j],b[h],a[h]];poly.append(p);faces.extend([[p[0],p[1],p[2]],[p[0],p[2],p[3]]])
 for j in range(len(rows[-1])):
  h=(j+1)%len(rows[-1]);p=[rows[-1][j],mid,rows[-1][h]];poly.append(p);faces.append(p)
 ears.append(np.asarray(faces,int));earPolys.extend(poly)
Q=np.asarray(Q,'float32').astype(float);ALL=np.vstack([F,*ears]);e=edges(ALL);bad=[u for u,l in e.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]];remaining=sum(len(l)==1 for l in e.values());assert not bad and remaining==len(d['neckBase'])
a=Q[ALL];N=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);A=np.linalg.norm(N,axis=1);assert(A>1e-12).all();N/=A[:,None]
strict=exact(Q,ALL,np.ones(len(ALL),bool));cross=[len(cross_exact(Q,F,Q,ear))for ear in ears]
seams=[[],[]]
for u,l in e.items():
 if len(l)!=2:continue
 i,j=[d[0]for d in l]
 if (i<len(F))!=(j<len(F)):
  a=max(i,j);k=0 if a<len(F)+len(ears[0])else 1;seams[k].append(float(np.degrees(np.arccos(np.clip(N[i]@N[j],-1,1)))))
rec={'scope':'Exact native full face plus actual rear and neck, true integrated bilateral side ear cut and pinna/concha on original parent surface with fixed source-scale support. No separate ear overlay or hidden root intersection; actual static head only.','sourceEarSupportApproxH':{'centerYZ':[yc,zc],'radiusYZ':[ry,rz],'tiltZ':tilt},'originalFrontPositionArrayExact':bool(np.array_equal(Q[:int(d['originalFrontCount'])],P[:int(d['originalFrontCount'])])),'rearTrianglesCutForEars':list(map(len,changed)),'rearTrianglesAfterEarCut':len(M),'actualEarProjectedCutPx2':cutareas,'earRootVertices':list(map(len,rims)),'earTriangles':list(map(len,ears)),'rootCoordinateMaxH':maxMatch,'usedWeldedVertices':len(np.unique(ALL)),'triangles':len(ALL),'onlyNeckBaseBoundaryEdges':remaining,'wrongWindingNonmanifold':len(bad),'degenerate':int((A<=1e-12).sum()),'strictGlobal':len(strict),'strictEarVsOtherPhysicalParts':cross,'strictPairExamples':strict[:12].tolist(),'actualEarRimFacetTurn':[{'edges':len(a),'p95Deg':float(np.percentile(a,95)),'maxDeg':max(a)}for a in seams],'actualEarBoundsH':[[Q[f].min((0,1)).tolist(),Q[f].max((0,1)).tolist()]for f in ears]}
print(json.dumps(rec,indent=2));assert not len(strict) and not sum(cross)
(O/'ears-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');np.savez_compressed(O/'complete.npz',P=Q,S=S,C=C,E0=E0,E1=E1,R=M,K=K,A=ears[0],B=ears[1],earRimA=np.asarray(rims[0]),earRimB=np.asarray(rims[1]),neckBase=d['neckBase'],originalFrontCount=d['originalFrontCount'])
(O/'ears-cage.json').write_text(json.dumps({'vertices':Q.tolist(),'faces':earPolys,'actualEarSharedRims':rims},separators=(',',':')))
