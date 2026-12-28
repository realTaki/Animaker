"""Cut a true source-scale oval aperture in the actual underside, then extend
an actual curved connected neck surface from the true cut boundary. Front
mesh is immutable. The neck uses the surrounding geometric tangent field;
no independent horizontal jaw ring, no hidden overlapping neck primitive."""
from pathlib import Path
import sys,json,collections,hashlib,os
import numpy as np
D=Path(__file__).resolve().parent;O=Path(os.environ.get('ANIMA_COMPLETE_DIR',str(D)));ST=D.parent.parent;sys.path.insert(0,str(ST.parents[1]/'base/qa'));sys.path.insert(0,'/home/ubuntu/animaker-migration62/consolidated-role-worktree/tasks/willow/studies/semantic-face-patch')
from strict_crossing_gate import exact,cross_exact
from planar_surface_cut import area,key,clip,ccwpoly,arrangement,triangulate
d=np.load(O/'rear.npz');P=d['P'];S,C,E0,E1,R=[d[k]for k in ('S','C','E0','E1','R')];F0=np.vstack([S,C,E0,E1]);Q=P.tolist();ret=[];modified=[];newmap={};maxMatch=0.
# Observed approximate upper neck in actual source f0/±side/back, source
# below garment collar unknown. Actual cut is source-scale physical XZ ellipse.
rx=.115;cz=-.022;rz=.126
t=np.arange(40)*2*np.pi/40;poly=ccwpoly(np.c_[rx*np.cos(t),cz+rz*np.sin(t)])*264
def get(v,f,T):
 global maxMatch
 for k,p in enumerate(T):
  if np.linalg.norm(p-v)<1e-7:return int(f[k])
 a,b,c=T;w=np.linalg.solve(np.stack((b-a,c-a),axis=1),v-a);y=P[f[0],1]+w[0]*(P[f[1],1]-P[f[0],1])+w[1]*(P[f[2],1]-P[f[0],1]);xyz=np.array([v[0]/264,y,v[1]/264]);k=key(v)
 if k in newmap:
  i=newmap[k];e=np.linalg.norm(Q[i]-xyz);maxMatch=max(maxMatch,e);assert e<1e-7;return i
 i=len(Q);Q.append(xyz);newmap[k]=i;return i
cutarea=0.
for j,f in enumerate(R):
 p=P[f];T=p[:,[0,2]]*264
 if area(T)<=1e-7 or p[:,1].min()>.17 or np.any(T.max(0)<poly.min(0))or np.any(T.min(0)>poly.max(0)):ret.append(f.tolist());continue
 v=clip(T,poly)
 if len(v)<3 or area(v)<=1e-7:ret.append(f.tolist());continue
 keep=[q for a in arrangement(T,v)for q in triangulate(a)]
 assert abs(sum(area(q)for q in keep)+area(v)-area(T))<1e-5
 cutarea+=area(v);modified.append(j)
 for q in keep:ret.append([get(x,f,T)for x in q])
M=np.asarray(ret,int);Q=np.asarray(Q,float)
assert abs(cutarea-area(poly))<1e-4,('incomplete or multiple actual underside projection',cutarea,area(poly))
def edges(f):
 e=collections.defaultdict(list)
 for k,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 return e
F=np.vstack([F0,M]);e=edges(F);bad=[u for u,l in e.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]];bd=[l[0][1:]for u,l in e.items()if len(l)==1];assert not bad
nextv={a:b for a,b in bd};assert len(nextv)==len(bd);st=min(nextv);ring=[st]
while nextv[ring[-1]]!=st:ring.append(nextv[ring[-1]])
assert len(ring)==len(bd)
# True geometric tangent at skin rim, weighted incident actual triangles.
a=Q[F];n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);norm=np.zeros_like(Q)
for j in range(3):np.add.at(norm,F[:,j],n)
norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-20)
# Actual physical meridian through cut rim and independently authored narrow
# upper/mid neck, flaring only on the hidden lower collar region.
points=Q[ring];rx0=points[:,0]/rx;rz0=(points[:,2]-cz)/rz;th=np.arctan2(rz0,rx0)
Q=Q.tolist();rows=[ring];neckFaces=[];neckPolys=[]
# Near-rim support to measure actual physical tangent; no blanket smoothing
# by stored material normals.
ts=[.015,.037,.068,.12,.20,.32,.48,.65,.82,1.]
for t in ts:
 line=[]
 for k,(v,th0)in enumerate(zip(points,th)):
  n0=norm[ring[k]];u=np.array([-v[0],0,cz-v[2]],float);u-=n0*(u@n0);u/=np.linalg.norm(u)
  p1=v+.015*u
  p2=np.array([.105*np.cos(th0),-.117,cz+.120*np.sin(th0)])
  p3=np.array([.124*np.cos(th0),-.205,cz+.133*np.sin(th0)])
  q=(1-t)**3*v+3*t*(1-t)**2*p1+3*t*t*(1-t)*p2+t**3*p3
  line.append(len(Q));Q.append(q.tolist())
 rows.append(line)
for a,b in zip(rows,rows[1:]):
 for j in range(len(a)):
  k=(j+1)%len(a);p=[a[j],b[j],b[k],a[k]];neckPolys.append(p);neckFaces.extend([[p[0],p[1],p[2]],[p[0],p[2],p[3]]])
Q=np.asarray(Q,'float32').astype(float);K=np.asarray(neckFaces,int);ALL=np.vstack([F,K]);e=edges(ALL);bad=[u for u,l in e.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]];bd=sum(len(l)==1 for l in e.values());assert not bad and bd==len(ring)
a=Q[ALL];N=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);ar=np.linalg.norm(N,axis=1);assert(ar>1e-12).all();N/=ar[:,None]
strict=exact(Q,ALL,np.ones(len(ALL),bool));cx=len(cross_exact(Q,F,Q,K))
seam=[]
for u,l in e.items():
 if len(l)==2 and (l[0][0]<len(F))!=(l[1][0]<len(F)):seam.append(float(np.degrees(np.arccos(np.clip(N[l[0][0]]@N[l[1][0]],-1,1)))))
rec={'scope':'Actual underside aperture in newly authored rear head, actual connected source-scale neck continuation with physical tangent-aware collar. Hidden lower length inferred, front exact. No ears yet. No overlapping neck root.','originalRearTriangleCount':len(R),'rearTrianglesCut':len(modified),'retainedRearTriangles':len(M),'neckTriangles':len(K),'requestedCutProjectedPx2':area(poly),'actualCutProjectedPx2':cutarea,'parentSeamMaxH':maxMatch,'originalFrontPositionArrayExact':bool(np.array_equal(Q[:int(d['originalFrontCount'])],P[:int(d['originalFrontCount'])])),'actualNeckRimVertices':len(ring),'neckBaseBoundaryEdges':bd,'weldedUsedVertices':len(np.unique(ALL)),'totalTriangles':len(ALL),'wrongWindingNonmanifold':len(bad),'degenerate':int((ar<=1e-12).sum()),'strictGlobal':len(strict),'strictNeckVsHead':cx,'strictPairExamples':strict[:20].tolist(),'actualNeckRimFacetTurn':{'edges':len(seam),'p95Deg':float(np.percentile(seam,95)),'maxDeg':max(seam)},'actualNeckRimBoundsH':[points.min(0).tolist(),points.max(0).tolist()]}
print(json.dumps(rec,indent=2));assert not len(strict)and not cx
(O/'neck-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');np.savez_compressed(O/'neck.npz',P=Q,S=S,C=C,E0=E0,E1=E1,R=M,K=K,neckRim=np.asarray(ring),neckBase=np.asarray(rows[-1]),originalFrontCount=d['originalFrontCount'])
(O/'neck-cage.json').write_text(json.dumps({'vertices':Q.tolist(),'faces':neckPolys,'actualSharedRim':ring},separators=(',',':')))
