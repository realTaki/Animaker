#!/usr/bin/env python3
"""Re-cut the exact prior fixed authoring lash/brow polygons on the actual
deformed physical skin/lid/optical facets. Keep physical geometry/materials
immutable. No source polygon retune, no per-camera effects, small constant
front chart separation on the same parent planes.
"""
import os
from pathlib import Path
import ast,json,hashlib,struct,numpy as np,copy,sys
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')));sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
from planar_surface_cut import area,clip,ccwpoly,triangulate
S=.414/350;src='continuous-broad-orbit-physical-only';out='continuous-broad-orbit-full'
raw=(D/(src+'.glb')).read_bytes();old=(D/'continuous-ear-portable.glb').read_bytes();parts=json.loads((D/'continuous-broad-orbit-mesh.json').read_text())[:11]
# Retrieve exact earlier authored observed polygon constants, not duplicate
# or alter source art. This prior source code is frozen role evidence.
tree=ast.parse(Path(__file__).with_name('continuous-face-features.py').read_text())
def literal(name):
 for x in tree.body:
  if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in x.targets):
   assert isinstance(x.value,ast.Call)
   return np.array(ast.literal_eval(x.value.args[0]),float)
 raise KeyError(name)
B=literal('B');width=literal('width');L=literal('L')
t=np.gradient(B,axis=0);t=t/np.linalg.norm(t,axis=1)[:,None];v=np.c_[-t[:,1],t[:,0]];BB=np.vstack([B+v*width[:,None],(B-v*width[:,None])[::-1]])
def px(P):return np.c_[140+P[:,0]/S,175-(P[:,1]-1.615)/S]
# Only actual positive-facing physical front source-chart triangles. Eye
# shell is continuous with its physical lid and optic patches. No 3D nearest
# point floating offset. Projected polygon clips on each old real triangle,
# so every output triangle shares a true parent plane in world coordinates.
host=[]
for k,p in enumerate(parts):
 P=np.asarray(p['P'],np.float32).astype(float);N=np.asarray(p['N'],np.float32).astype(float);F=np.asarray(p['F'],int)
 for i,tr in enumerate(F):
  q=P[tr];X=px(q)
  if area(X)>=-1e-5 or q[:,2].mean()<.035:continue
  host.append((k,i,q,N[tr],X))
reports=[]
for side in (1,-1):
 for polygon,name,mat,offset in [(L,'corrected fixed upper lash','ink',.00032),(BB,'slender fixed eyebrow','brow',.00024)]:
  poly=polygon.copy();poly[:,0]=140+side*(poly[:,0]-140);D1=triangulate(ccwpoly(poly));P=[];N=[];F=[];K={};areaActual=0;err=[];parents=[]
  for k,i,q,n,T in host:
   if np.any(T.max(0)<poly.min(0))or np.any(T.min(0)>poly.max(0)):continue
   for t in D1:
    p1=clip(ccwpoly(T),t)
    if len(p1)<3 or area(p1)<1e-5:continue
    try:
     triangles=triangulate(p1)
    except AssertionError:
     # Convex clipped parent facet may retain exact collinear edge points.
     # One interior center fan preserves these real endpoints without a
     # zero-area last ear. Only affected pigment polygon fallback.
     p1=ccwpoly(p1);c=p1.mean(0);triangles=[np.array([a,b,c])for a,b in zip(p1,np.roll(p1,-1,axis=0))if area(np.array([a,b,c]))>1e-8]
    for tr in triangles:
     ids=[];hostP=[]
     for z in tr[::-1]:
      w=np.linalg.solve(np.vstack([T.T,np.ones(3)]),np.r_[z,1]);p=w@q;n1=w@n;n1/=np.linalg.norm(n1);hostP.append(p.copy());p[2]+=offset
      key=tuple(np.round(p,8))
      if key not in K:K[key]=len(P);P.append(p.tolist());N.append(n1.tolist())
      ids.append(K[key])
     if len(set(ids))==3:
      F.append(ids);parents.append((k,i));areaActual+=area(tr)
  A=np.asarray(P,np.float32).astype(float);B1=np.asarray(N,np.float32).astype(float);I=np.asarray(F,int);q=A[I];a=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
  keep=a>1e-12;I=I[keep]
  uniq=np.unique(I);mp={int(x):i for i,x in enumerate(uniq)};I=np.asarray([[mp[int(x)]for x in z]for z in I],int);A=A[uniq];B1=B1[uniq]
  name1=('R'if side>0 else 'L')+' '+name
  parts.append({'name':name1,'P':A.tolist(),'N':B1.tolist(),'F':I.tolist(),'faces':I.tolist(),'material':mat})
  reports.append({'name':name1,'actualV':len(A),'actualT':len(I),'fixedZSeparationMm':offset*1000,'sourceAuthoredPolygonAreaPx2':abs(area(poly)),'actualProjectedRegionAreaPx2':areaActual,'actualAreaCoverage':areaActual/abs(area(poly)),'parentPhysicalFacetCount':len(set(parents))})
def weld(pp):
 P=[];F=[];K={}
 for p in pp:
  ids=[]
  for q in np.asarray(p['P'],np.float32):
   key=tuple(q)
   if key not in K:K[key]=len(P);P.append(q.tolist())
   ids.append(K[key])
  F.extend([[ids[i]for i in f]for f in p['F']])
 return np.asarray(P,float),np.asarray(F,int)
A,I=weld(parts);strict=exact(A,I,np.ones(len(I),bool))
r={'scope':'Fixed original prior brow/lash polygons re-cut on actual broad-orbit physical facets, constant front-chart separation. No physical geometry or source/material changes. Full ordinary candidate only if exact strict physical+pigment gate passes.',
'physicalDiagnosticGlbSha256':hashlib.sha256(raw).hexdigest(),'previousFullGlbSha256':hashlib.sha256(old).hexdigest(),'physicalParts':11,'strictAllPairs':strict.tolist(),'pigment':reports}
(D/(out+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');(D/(out+'-mesh.json')).write_text(json.dumps(parts,indent=2)+'\n');print(r)
if len(strict)or any(x['actualAreaCoverage']<.995 or x['actualAreaCoverage']>1.005 for x in reports):raise SystemExit('REJECT fixed pigment shape/attachment; no full GLB')
def parse(raw):
 n,t=struct.unpack_from('<II',raw,12);assert t==0x4E4F534A;j=json.loads(raw[20:20+n]);off=20+n;l,t=struct.unpack_from('<II',raw,off);assert t==0x004E4942;return j,raw[off+8:off+8+l]
g,buf=parse(raw);orig,ob=parse(old);basebuf=buf
root=g['scenes'][0]['nodes'][0];assert orig['scenes'][0]['nodes'][0]==root;g['nodes'][root]['children']=orig['nodes'][root]['children'][:]
for k,p in enumerate(parts[11:],11):
 pr=g['meshes'][k]['primitives'][0]
 for sem,key,dt,kind,ct,target in [('POSITION','P','<f4','VEC3',5126,34962),('NORMAL','N','<f4','VEC3',5126,34962),('indices','F','<u2','SCALAR',5123,34963)]:
  A=np.asarray(p[key],dtype=dt);A=A.reshape(-1,1)if sem=='indices'else A
  start=len(buf);assert start%4==0;buf+=A.tobytes();l=A.nbytes;buf+=b'\0'*((-len(buf))%4)
  g['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':l,'target':target})
  g['accessors'].append({'bufferView':len(g['bufferViews'])-1,'componentType':ct,'type':kind,'count':len(A),'min':A.min(0).tolist(),'max':A.max(0).tolist()})
  if sem=='indices':pr['indices']=len(g['accessors'])-1
  else:pr['attributes'][sem]=len(g['accessors'])-1
g['buffers'][0]['byteLength']=len(buf);j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
b=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
n,nb=parse(b);g0,b0=parse(raw);assert nb[:len(b0)]==b0 and n['meshes'][:11]==g0['meshes'][:11]and n['materials']==g0['materials']and n['textures']==g0['textures']and n['images']==g0['images']
(D/(out+'.glb')).write_bytes(b);r['actualFullGlbSha256']=hashlib.sha256(b).hexdigest();r['physicalBinaryPrefixAndMeshesExact']=True;(D/(out+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print('actual full',r['actualFullGlbSha256'])
