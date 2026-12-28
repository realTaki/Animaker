"""Geometric join audit for two independently indexed triangular carrier patches.

A caller supplies an ordered, explicit one-to-one boundary vertex correspondence;
the module never discovers a join by nearest geometry. This diagnoses a discrete
join, not analytic C1/C2 continuity, whole-mesh collision, or artistic likeness.
"""
from __future__ import annotations
import collections
import numpy as np

def _unit(a,eps=1e-14):
 a=np.asarray(a,float)
 n=np.linalg.norm(a,axis=-1)
 if np.any(~np.isfinite(n)) or np.any(n<=eps):raise ValueError("non-finite or zero direction")
 return a/n[...,None]

def _angle(a,b):
 # atan2 returns stable near-zero and near-pi angles for normalized directions.
 a=_unit(a);b=_unit(b)
 return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1)))

def _summary(values):
 v=np.asarray(values,float)
 if not v.size:return {"count":0,"p50":None,"p95":None,"max":None}
 if not np.all(np.isfinite(v)):raise ValueError("nonfinite measurement")
 return {"count":int(v.size),"p50":float(np.median(v)),"p95":float(np.percentile(v,95)),"max":float(v.max())}

def _surface(P,F,N,origin,scale):
 p0=np.asarray(P);n0=np.asarray(N)
 if p0.dtype.kind not in 'iuf' or n0.dtype.kind not in 'iuf':raise ValueError('real numeric position/normal arrays required')
 p=p0.astype(float);f0=np.asarray(F);n=n0.astype(float)
 if p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all():raise ValueError("positions must be finite Nx3")
 if f0.ndim!=2 or f0.shape[1]!=3 or len(f0)==0 or f0.dtype.kind not in 'iu':raise ValueError("triangles must be integer Tx3")
 if np.any(f0<0) or np.any(f0>=len(p)):raise ValueError("triangle index out of range")
 f=f0.astype(np.int64)
 if np.any(np.diff(np.sort(f,axis=1),axis=1)==0) or len(np.unique(np.sort(f,axis=1),axis=0))!=len(f):raise ValueError("repeated index or duplicate triangle")
 if n.shape!=p.shape or not np.isfinite(n).all():raise ValueError("stored normals must be finite Nx3")
 n=_unit(n)
 q=(p-origin)/scale
 if not np.isfinite(q).all():raise ValueError("invalid normalization")
 a,b,c=np.moveaxis(q[f],1,0)
 cn=np.cross(b-a,c-a);gn=_unit(cn,eps=1e-13)
 edges=collections.defaultdict(list)
 for i,t in enumerate(f):
  for k in range(3):
   a,b=int(t[k]),int(t[(k+1)%3]);edges[tuple(sorted((a,b)))].append((int(i),a,b,int(t[(k+2)%3])))
 for v in edges.values():
  if len(v)>2 or len(v)==2 and v[0][1:3]!=v[1][1:3][::-1]:raise ValueError("nonmanifold or inconsistent oriented interior edge")
 return q,f,n,gn,edges

def _rim(a,b,nA,nB):
 a=np.asarray(a);b=np.asarray(b)
 if a.ndim!=1 or b.shape!=a.shape or len(a)<3 or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu':raise ValueError("ordered integer closed loops of equal length required")
 if len(np.unique(a))!=len(a) or len(np.unique(b))!=len(b):raise ValueError("correspondence must be one-to-one")
 if a.min()<0 or a.max()>=nA or b.min()<0 or b.max()>=nB:raise ValueError("rim index out of range")
 return a.astype(np.int64),b.astype(np.int64)

def _validate_rim_fan(F,E,rim):
 # A true manifold boundary point has one connected incident link path
 # terminating in exactly its two explicit mapped boundary neighbours.
 # Edge incidence alone allows disjoint closed or open triangle fans at one
 # vertex; this would otherwise masquerade as a valid two-sided seam.
 for k,v in enumerate(rim):
  v=int(v);want={int(rim[k-1]),int(rim[(k+1)%len(rim)])}
  links=collections.defaultdict(set);actual=set()
  for key,edge in E.items():
   if v in key and len(edge)==1:actual.add(key[0] if key[1]==v else key[1])
  if actual!=want:raise ValueError("mapped seam vertex has extra or missing boundary edges")
  for t in F[np.any(F==v,axis=1)]:
   a,b=map(int,t[t!=v]);links[a].add(b);links[b].add(a)
  if not links or {u for u,x in links.items()if len(x)==1}!=want or any(len(x) not in (1,2)for x in links.values()):raise ValueError("mapped seam vertex link is not one boundary path")
  seen=set();stack=[next(iter(links))]
  while stack:
   x=stack.pop()
   if x in seen:continue
   seen.add(x);stack.extend(links[x]-seen)
  if len(seen)!=len(links):raise ValueError("mapped seam vertex link has disconnected fans")

def _one(E,i,j):
 v=E.get(tuple(sorted((int(i),int(j)))))
 if not v or len(v)!=1:raise ValueError("mapped seam edge must be a physical single-sided boundary edge")
 return v[0]

def _neighbors(gn,E,faces):
 r={}
 for e,z in E.items():
  if len(z)==2 and (z[0][0] in faces or z[1][0] in faces):
   r[e]=float(_angle(gn[z[0][0]],gn[z[1][0]]))
 return r

def audit_join(PA,FA,NA,PB,FB,NB,rimA,rimB,*,position_tolerance,units,seam_kind='smooth'):
 """Closed seam audit. Inputs are two surface meshes already in a common
 coordinate frame/units; per-vertex stored normals and actual triangles.
 No weld, retopology, deformation, collision proof, or threshold-based art claim.

 Position tolerance is in caller's units. Returned dihedrals are degrees.
 Cross-strip normal-turn proxy is radians per input unit, not curvature truth.
 """
 if not isinstance(units,str) or not units.strip():raise ValueError("explicit units required")
 if seam_kind not in ('smooth','intentional_crease'):raise ValueError('seam semantic kind must be explicit')
 if isinstance(position_tolerance,(bool,np.bool_)) or not isinstance(position_tolerance,(int,float,np.integer,np.floating)) or not np.isfinite(position_tolerance) or position_tolerance<=0:raise ValueError("positive finite position tolerance required")
 AA=np.asarray(PA);BB=np.asarray(PB)
 if AA.dtype.kind not in 'iuf' or BB.dtype.kind not in 'iuf':raise ValueError('real numeric geometry required')
 A0=AA.astype(float);B0=BB.astype(float)
 if any(x.ndim!=2 or x.shape[1]!=3 or len(x)<3 or not np.isfinite(x).all() for x in (A0,B0)):raise ValueError("finite geometry arrays required")
 # Translate before scaling; model near non-origin and unit changes are safe.
 origin=A0[0].copy();both=np.vstack([A0-origin,B0-origin])
 scale=np.max(np.abs(both))
 if not np.isfinite(scale) or scale<=0:raise ValueError("invalid model extent")
 a,fa,na,ga,ea=_surface(A0,FA,NA,origin,scale);b,fb,nb,gb,eb=_surface(B0,FB,NB,origin,scale)
 ra,rb=_rim(rimA,rimB,len(a),len(b))
 _validate_rim_fan(fa,ea,ra);_validate_rim_fan(fb,eb,rb)
 gaps=np.linalg.norm(a[ra]-b[rb],axis=1)*scale
 if not np.isfinite(gaps).all():raise ValueError("invalid positional gap")
 nmatch=_angle(na[ra],nb[rb])
 # Same physical boundary order. Internal orientations must oppose.
 # Per-edge external-to-internal third vertex is a real geometric witness.
 entries=[];faBand=set();fbBand=set()
 for k,(i,j,h,l) in enumerate(zip(ra,np.roll(ra,-1),rb,np.roll(rb,-1))):
  eA=_one(ea,i,j);eB=_one(eb,h,l)
  sameA=(eA[1:3]==(int(i),int(j)));sameB=(eB[1:3]==(int(h),int(l)))
  ua=_unit(a[j]-a[i]);ub=_unit(b[l]-b[h]);t=_unit(ua+ub)
  faceA,faceB=eA[0],eB[0];thirdA,thirdB=eA[3],eB[3];faBand.add(faceA);fbBand.add(faceB)
  ma=.5*(a[i]+a[j]);mb=.5*(b[h]+b[l])
  da=a[thirdA]-ma;db=b[thirdB]-mb
  da-=t*np.dot(t,da);db-=t*np.dot(t,db)
  ha=np.linalg.norm(da);hb=np.linalg.norm(db)
  if min(ha,hb)<=1e-13:raise ValueError("seam adjacent triangle has no transverse extent")
  # A mid-edge common stored normal: report its angular mismatch to physical
  # planes; project off the edge tangent to measure signed cross-strip slope.
  naMid=_unit(na[i]+na[j]);nbMid=_unit(nb[h]+nb[l])
  ns=_unit(naMid+nbMid) if seam_kind=='smooth' else naMid
  np0=_unit(ns-t*np.dot(ns,t));co=_unit(np.cross(np0,t))
  xa=float(np.dot(da,co));xb=float(np.dot(db,co))
  za=float(np.dot(da,np0));zb=float(np.dot(db,np0))
  sideTol=1e-10
  opposite=bool(abs(xa)>sideTol and abs(xb)>sideTol and np.sign(xa)!=np.sign(xb))
  daAngle=float(_angle(da,-db));faceAngle=float(_angle(ga[faceA],gb[faceB]))
  item={"edge":int(k),"aRim":[int(i),int(j)],"bRim":[int(h),int(l)],"aTriangle":faceA,"bTriangle":faceB,
        "oppositeOrientedHalfEdges":bool(sameA!=sameB),"aThird":thirdA,"bThird":thirdB,
        "aEdgeLength":float(np.linalg.norm(a[j]-a[i])*scale),"bEdgeLength":float(np.linalg.norm(b[l]-b[h])*scale),
        "tangentAngleDeg":float(_angle(ua,ub)),"storedNormalAngleDeg":float(_angle(naMid,nbMid)),
        "physicalDihedralDeg":faceAngle,"coNormalMismatchDeg":daAngle,
        "storedNormalToAPlaneDeg":float(_angle(ns,ga[faceA])),"storedNormalToBPlaneDeg":float(_angle(ns,gb[faceB])),
        "storedNormalEdgeOrthogonalityDeviationDeg":float(abs(90-_angle(ns,t))),
        "aTransverseExtent":float(ha*scale),"bTransverseExtent":float(hb*scale),
        "aSignedCoNormalOffset":float(xa*scale),"bSignedCoNormalOffset":float(xb*scale),
        "oppositeSidesOfStoredTangent":opposite,
        "aSignedSlopeDeg":float(np.degrees(np.arctan2(za,abs(xa)))),"bSignedSlopeDeg":float(np.degrees(np.arctan2(zb,abs(xb))))}
  span=(ha+hb)*scale/3
  turn_valid=bool(seam_kind=='smooth' and opposite and sameA!=sameB and max(gaps[k],gaps[(k+1)%len(ra)])<=position_tolerance)
  item["normalTurnRadPerUnit"]=float(np.radians(faceAngle)/span) if turn_valid else None
  entries.append(item)
 summ_keys=['aEdgeLength','bEdgeLength','tangentAngleDeg','storedNormalAngleDeg','physicalDihedralDeg','coNormalMismatchDeg','storedNormalToAPlaneDeg','storedNormalToBPlaneDeg','storedNormalEdgeOrthogonalityDeviationDeg','aTransverseExtent','bTransverseExtent','normalTurnRadPerUnit']
 summary={k:_summary([v[k] for v in entries if v[k] is not None])for k in summ_keys}
 adjA=_neighbors(ga,ea,faBand);adjB=_neighbors(gb,eb,fbBand)
 summary['aAdjacentInteriorDihedralDeg']=_summary(list(adjA.values()))
 summary['bAdjacentInteriorDihedralDeg']=_summary(list(adjB.values()))
 # Different parts can have a geometric gap and still angle-comparable only
 # descriptively; no seam continuity claimed unless gap + orientation pass.
 return {"scope":"actual discrete triangle seam; no analytic continuity, global collision, or art claim","units":units,"seamKind":seam_kind,"storedPlaneReference":"shared mean" if seam_kind=="smooth" else "A-side only; intentional crease, not a smoothness gate","rimVertices":len(ra),"rimEdges":len(entries),
         "positionTolerance":float(position_tolerance),"positionGap":_summary(gaps),"maxPositionGap":float(gaps.max()),
         "storedVertexNormalAngleDeg":_summary(nmatch),"positionCompatible":bool(gaps.max()<=position_tolerance),
         "allHalfEdgesOpposite":all(v['oppositeOrientedHalfEdges']for v in entries),
         "oppositeSideCount":sum(v['oppositeSidesOfStoredTangent']for v in entries),
         "sameOrDegenerateSideCount":sum(not v['oppositeSidesOfStoredTangent']for v in entries),
         "metrics":summary,"edges":entries}
