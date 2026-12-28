#!/usr/bin/env python3
"""Extract two physical, source-guided eye openings from the SAME original
continuous Willow carrier. All original uncut facets keep exact physical P/I.
New facets are constrained to their old triangle planes, not projected onto
a fresh lid sphere or independently fitted patch. No third-party mesh data.

The front guide is an approximate manually read aperture (white + visible
iris boundary, not the upper lash silhouette) from source f0. A symmetric
first authoring pair is intentional; the other recorded views test the
result visually, not exact camera truth or unseen 3D correspondence.
"""
from pathlib import Path
import os
import json,struct,hashlib
from collections import defaultdict
import numpy as np
import sys
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ['ANIMAKE_WILLOW_STUDY_DIR']) if 'ANIMAKE_WILLOW_STUDY_DIR' in os.environ else BASE/'dist/face-semantic-study'
sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
S=.414/350
stem='continuous-base-local-c1';out='continuous-eyes-extracted'
raw=(D/(stem+'.glb')).read_bytes();nj,_=struct.unpack_from('<II',raw,12);g=json.loads(raw[20:20+nj]);op=20+nj;size,_=struct.unpack_from('<II',raw,op);buf=raw[op+8:op+8+size]
def arr(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt=np.dtype({5121:'<u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);c={'SCALAR':1,'VEC3':3}[a['type']]
 return np.ndarray((a['count'],c),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',c*dt.itemsize),dt.itemsize)).copy()
pr=g['meshes'][0]['primitives'][0]
P=arr(pr['attributes']['POSITION']).astype(float);N=arr(pr['attributes']['NORMAL']).astype(float);F=arr(pr['indices']).reshape(-1,3).astype(int)
source=json.loads((D/(stem+'-mesh.json')).read_text())[0]
assert np.array_equal(P,np.asarray(source['P'],np.float32).astype(float)) and np.array_equal(F,source['F'])
xy=np.c_[140+P[:,0]/S,175-(P[:,1]-1.615)/S]
# Actual visual traced from 280×350 source f0, upper white/iris transition and
# lower soft aperture boundary. Not the long outer black eyelash silhouette.
E=np.array([(168.5,181),(171.8,174.7),(178.5,170.5),(186.5,169.2),(194.5,170),(202.5,173),(210.7,179),(212.5,183),(209.5,188.8),(202.8,194.6),(193.5,201.1),(185.0,202.5),(178.5,198.6),(172.8,191.2),(168.9,185.4)])
E2=E.copy();E2[:,0]=280-E2[:,0];eyes=[E,E2[::-1]]
from planar_surface_cut import cross,area,key,clean,inside,clip,on_segment,ccwpoly,arrangement,triangulate
globalP=[p.tolist()for p in P];globalN=[n.tolist()for n in N];labels=source['labels'][:];pool={};skins=[];optics=[[],[]];parents=[[],[],[]];originalKept=[];changed=[];nnew=0
for k,tri in enumerate(F):
 T=xy[tri];sgn=area(T)
 # Positive world front normal -> negative signed area in image y-down.
 # Use only front-facing local eye chart; back/occiput/near-ear unrelated.
 if sgn>=-1e-5 or P[tri,2].mean()<.035:
  skins.append(tri.tolist());parents[0].append(k);originalKept.append(k);continue
 Tccw=ccwpoly(T)
 hits=[]
 for j,Ew in enumerate(eyes):
  if np.any(T.max(0)<Ew.min(0))or np.any(T.min(0)>Ew.max(0)):continue
  Q=clip(Tccw,Ew)
  if len(Q)>=3 and area(Q)>1e-7:hits.append((j,Q))
 if not hits:
  skins.append(tri.tolist());parents[0].append(k);originalKept.append(k);continue
 assert len(hits)==1,('both eye apertures in one triangle',k)
 j,Q=hits[0];changed.append(k)
 for poly in [Q]:assert area(poly)>0
 loops=arrangement(Tccw,Q)
 assert abs(sum(area(z)for z in loops)+area(Q)-area(Tccw))<2e-5,('area loss',k)
 def lift(p):
  z=np.linalg.solve(np.vstack([T.T,np.ones(3)]),np.r_[p,1])
  assert min(z)>-1e-7
  if z.max()>1-1e-8:return int(tri[z.argmax()])
  pp=z@P[tri];nn=z@N[tri];nn/=np.linalg.norm(nn)
  pk=tuple(np.round(pp,8))
  if pk in pool:
   i=pool[pk];assert np.linalg.norm(pp-globalP[i])<3e-8;return i
  i=len(globalP);pool[pk]=i;globalP.append(pp.tolist());globalN.append(nn.tolist());labels.append(f'aperture.{j}.cut.{i}');return i
 def emit(poly,target,owner):
  for tr in triangulate(poly):
   ids=[lift(p)for p in tr[::-1]]
   assert len(set(ids))==3;target.append(ids);parents[owner].append(k)
 for z in loops:emit(z,skins,0)
 emit(Q,optics[j],j+1)
Gp=np.asarray(globalP,np.float32).astype(float);Gn=np.asarray(globalN,np.float32).astype(float)
parts=[]
def edge_map(A):
 e=defaultdict(list)
 for k,f in enumerate(A):
  for a,b in zip(f,np.roll(f,-1)):e[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 return e
def boundary(A):
 e=edge_map(A);assert all(len(v)<=2 and(len(v)!=2 or v[0][1]==v[1][2])for v in e.values())
 return {k for k,v in e.items()if len(v)==1}
def make_part(name,faces,owner):
 A=np.array(faces,int);ids=np.unique(A);inv={int(a):i for i,a in enumerate(ids)};f=np.array([[inv[int(a)]for a in tr]for tr in A],int)
 return {'name':name,'P':Gp[ids].tolist(),'N':Gn[ids].tolist(),'F':f.tolist(),'faces':f.tolist(),'labels':[labels[i] for i in ids],'carrierVertexIds':ids.tolist(),'carrierParentTriangleIds':parents[owner]}
outnames=['Continuous skin with two true physical eye openings','Viewer-right conformal optical carrier (no sphere)','Viewer-left conformal optical carrier (no sphere)']
allf=np.array(skins+optics[0]+optics[1],int)
oldBoundary=boundary(F);newBoundary=boundary(allf)
assert oldBoundary==newBoundary,('welded topology boundary mismatch',len(oldBoundary),len(newBoundary),oldBoundary^newBoundary)
skinBoundary=boundary(skins);eyeBoundary=[boundary(z)for z in optics]
assert skinBoundary==oldBoundary|eyeBoundary[0]|eyeBoundary[1]
assert not eyeBoundary[0]&eyeBoundary[1]
# Every eye separately has exactly one simple boundary cycle.
for b in eyeBoundary:
 degree=defaultdict(list)
 for a,c in b:degree[a].append(c);degree[c].append(a)
 assert all(len(v)==2 for v in degree.values())
 seen=set();todo=[next(iter(degree))]
 while todo:
  k=todo.pop()
  if k in seen:continue
  seen.add(k);todo.extend(degree[k])
 assert len(seen)==len(degree)
parts=[make_part(outnames[0],skins,0),make_part(outnames[1],optics[0],1),make_part(outnames[2],optics[1],2)]
strict=exact(Gp,allf,np.ones(len(allf),bool));assert len(strict)==0,strict[:8]
# Each split triangle stays on its old physical plane after real Float32
# storage; the cut is topology only. No change to old preserved normal rows.
err=[];angles=[];q=Gp[allf];par=np.asarray(parents[0]+parents[1]+parents[2]);qp=P[F[par]]
pn=np.cross(qp[:,1]-qp[:,0],qp[:,2]-qp[:,0]);pn/=np.linalg.norm(pn,axis=1)[:,None]
err=np.abs(np.einsum('ijk,ik->ij',q-qp[:,0,None,:],pn))
norm=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);aa=np.linalg.norm(norm,axis=1);assert aa.min()>1e-12
norm/=aa[:,None];ang=np.degrees(np.arccos(np.clip(np.sum(norm*pn,axis=1),-1,1)))
# The cut does not create skin folds; any actual existing macro facets remain.
r={'scope':'Topological aperture and inherited conformal optical patch only; source f0 aperture manually observed, mirror first assumption; no iris, lid thickness, mouth or ears; no aesthetic qualification.',
'carrierSha256':hashlib.sha256(raw).hexdigest(),'originalV':len(P),'originalT':len(F),'exactUncutCarrierTriangles':len(originalKept),'cutCarrierTriangles':len(changed),'newWeldedV':len(Gp),'newT':len(allf),
'parts':[{'name':p['name'],'vertices':len(p['P']),'triangles':len(p['F'])}for p in parts],
'eyeBoundaryEdges':[len(z)for z in eyeBoundary],'neckBoundaryEdges':len(oldBoundary),'physicalStrictAll':int(len(strict)),
'maxNewVertexDeviationFromOriginalPlaneM':float(err.max()),'maxPhysicalFacetNormalChangeDegRounding':float(ang.max()),'minAreaM2':float(aa.min()/2),
'oldPosNormalExact':bool(np.array_equal(Gp[:len(P)],P)and np.array_equal(Gn[:len(N)],N)), 'sourceAperturePolygonPx':eyes[0].tolist(),
'oldUncutCarrierTriangleIds':originalKept,'cutCarrierTriangleIds':changed}
(D/(out+'-mesh.json')).write_text(json.dumps(parts,indent=2)+'\n');(D/(out+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n')
print({k:v for k,v in r.items()if k not in ('oldUncutCarrierTriangleIds','cutCarrierTriangleIds','sourceAperturePolygonPx')})
