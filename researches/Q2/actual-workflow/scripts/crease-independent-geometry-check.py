"""Private actual reconstructed strip readback and placement gate.
The known original neighbouring source geometry is evaluation-only; no
post-fit correction. Absolute zero intersections not assumed for layered ink.
"""
from pathlib import Path
import os
import sys,json,struct
import numpy as np
from collections import defaultdict
D=Path(__file__).parent
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
sys.path.insert(0,os.path.join(os.environ['ANIMAKER_Q2_REPO'],'base/qa'))
from strict_crossing_gate import exact,cross_exact
# Exact source component category classification from original raw coords,
# same as preparing scene masks. Use only here as known evaluation truth.
fi=np.flatnonzero(Part==2);F=I[fi];ids=np.unique(F);_,iv=np.unique(np.rint(raw['P'][ids]*1e7).astype(np.int64),axis=0,return_inverse=True);L=dict(zip(ids,iv));W=np.array([[L[q]for q in t]for t in F]);C=defaultdict(list)
for j,t in enumerate(W):
 for q in t:C[q].append(j)
left=set(range(len(F)));G=[];body=[]
while left:
 todo=[left.pop()];g=[]
 while todo:
  j=todo.pop();g.append(j)
  for q in W[j]:
   for k in C[q]:
    if k in left:left.remove(k);todo.append(k)
 if len(g)==20:G.append(fi[g])
 else:body.extend(fi[g])
assert len(G)==2 and len(body)==1390
G=sorted(G,key=lambda g:P[I[g]].mean(1)[:,0].mean());other=I[(Part<=6)&~np.isin(np.arange(len(I)),np.concatenate(G))];skin=I[np.r_[np.flatnonzero(Part==1),np.array(body)]]
def read(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);bb=b[28+n:]
 def a(k):
  x=j['accessors'][k];v=j['bufferViews'][x['bufferView']];dt=np.dtype({5126:'<f4',5125:'<u4'}[x['componentType']]);nc={'VEC3':3,'SCALAR':1}[x['type']]
  return np.ndarray((x['count'],nc),dt,bb,v.get('byteOffset',0)+x.get('byteOffset',0))
 p=a(0).astype(float)*scale;p[:,1]*=-1;return p,a(2).reshape(-1,3)[:,[0,2,1]]
def gate(p,t):
 E=defaultdict(list)
 for tri in t:
  for a,b in zip(tri,np.roll(tri,-1)):E[tuple(sorted((a,b)))].append((a,b))
 deg=defaultdict(list)
 for a,b in [k for k,v in E.items()if len(v)==1]:deg[a].append(b);deg[b].append(a)
 left=set(deg);loops=0
 while left:
  todo=[left.pop()];loops+=1
  while todo:
   for q in deg[todo.pop()]:
    if q in left:left.remove(q);todo.append(q)
 ar=.5*np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
 return {'vertices':len(p),'triangles':len(t),'orphans':len(p)-len(np.unique(t)),'boundaryLoops':loops,'boundaryNonDegree2':sum(len(v)!=2 for v in deg.values()),'sameWinding':sum(len(v)==2 and v[0]==v[1]for v in E.values()),'nonmanifold':sum(len(v)>2 for v in E.values()),'strictSelf':len(exact(p/scale,t,np.ones(len(t),bool))),'minAreaM2':float(ar.min()/scale**2),'strictWithSameKnownSkinEvaluation':len(cross_exact(p/scale,t,P/scale,skin)),'strictWithOtherWholeKnownFaceLayersEvaluation':len(cross_exact(p/scale,t,P/scale,other))}
out={'scope':'Known original source neighbouring solids act only as independent postfit placement/strict crossing evaluation. Shared true tangency, coplanarity, adjacency and minimum clearance not certified. No assembly correction or new game geometry release.','sourceOriginalContacts':[], 'candidates':{}}
for g in G:
 out['sourceOriginalContacts'].append({'triangles':len(g),'withSameKnownSkin':len(cross_exact(P/scale,I[g],P/scale,skin)),'withOtherOriginalKnownFace':len(cross_exact(P/scale,I[g],P/scale,other))})
for kind in ['scene','isolated']:
 path=D/f'private-crease-{kind}-results.json'
 if not path.exists():continue
 r=json.loads(path.read_text())
 for model,m in r['models'].items():
  pieces=[];parts=[]
  for j in [0,1]:
   f=D/f'crease-{kind}-{model}-{j}.glb';assert sha(f)==m['actualParts'][j]['sha'];p,t=read(f);pieces.append((p,t));parts.append({'sha':sha(f),**gate(p,t)})
  out['candidates'][kind+'-'+model]={'parts':parts,'mutualStrict':len(cross_exact(pieces[0][0]/scale,pieces[0][1],pieces[1][0]/scale,pieces[1][1]))}
f=D/'crease-independent-geometry-receipt.json';f.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print('receipt',sha(f))
