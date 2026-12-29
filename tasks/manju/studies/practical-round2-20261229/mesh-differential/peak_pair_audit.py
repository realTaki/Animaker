"""Actual native same-state changed head part pairs at rest+10 original clip peaks.
Only pairs incident to actually changed P/N/morph domains, untouched native P/I proven exact.
No fit or new render. Exact crossing predicate and triangle identity as in prior qa.py.
"""
from pathlib import Path
import sys,time,json,itertools
import numpy as np
D=Path(__file__).parent;B=D.parent;S=B/'prior-assisted';sys.path.insert(0,str(S));import anatomical_fit as prev
from posed_glb import PosedGLB,Part
from strict_crossing_gate import cross_exact
T=time.monotonic();A=prev.A;C=PosedGLB(D/'candidate-mesh-differential.glb');v=json.loads((D/'direct-verification.json').read_text());changed={x['name']for x in v['actualChanged']};stable=set(v['unchangedRawParts'])

def physical(m):
 raw={p.name:p for p in m.parts()};surfaces={n:(node,pr)for node,j,n,pr in m.surfaces()};mp={}
 for k,p in raw.items():
  n0,pr=surfaces[k];ex=m.doc['meshes'][m.doc['nodes'][n0]['mesh']].get('extras',{}).get('physicalVertexMap')
  if ex is None:
   _,idx,ii=np.unique(p.points,axis=0,return_index=True,return_inverse=True);mp[k]=(idx,ii.reshape(-1),False)
  else:ii=np.array(ex,int);mp[k]=(None,ii,True)
 def convert(p):
  idx,ii,known=mp[p.name]
  if known:
   V=np.zeros((ii.max()+1,3));V[ii]=p.points;assert np.max(abs(V[ii]-p.points))<1e-8
  else:
   V=p.points[idx]
   if np.max(abs(V[ii]-p.points))>1e-7:return p
  return Part(p.name,V,ii[p.triangles],p.two_sided)
 return convert

def groups(m,conv,clip):
 g=[conv(p)for p in m.parts(clip=clip,time=.5)];head=[p for p in g if p.name.startswith('new-head.')];hair=[p for p in g if p.name.startswith('new-hair.')]
 out={}
 for k,pairs in [('head×head',itertools.combinations(head,2)),('head×hair',itertools.product(head,hair))]:
  r={}
  for a,b in pairs:
   if not(set([a.name,b.name])&changed):continue
   if np.any(a.points.max(0)<b.points.min(0))or np.any(b.points.max(0)<a.points.min(0)):continue
   q=cross_exact(a.points,a.triangles,b.points,b.triangles)
   if len(q):r[(a.name,b.name)]={tuple(x)for x in q.tolist()}
  out[k]=r
 return out
convA,convC=physical(A),physical(C);states=[]
for clip in [None]+[a['name']for a in A.doc['animations']]:
 a=groups(A,convA,clip);b=groups(C,convC,clip);r={'clip':clip,'time':0.5 if clip else 0,'families':{}}
 for family in a:
  u,v=a[family],b[family];r['families'][family]={'baselineChangedIncidentNamedPairs':[{"parts":list(k),"count":len(vv)}for k,vv in u.items()],'candidateChangedIncidentNamedPairs':[{'parts':list(k),'count':len(vv)}for k,vv in v.items()],'newNamedPairs':[list(k)for k in sorted(v.keys()-u.keys())],'addedExactTriangleIDs':sum(len(v.get(k,set())-u.get(k,set()))for k in u.keys()|v.keys()),'removedExactTriangleIDs':sum(len(u.get(k,set())-v.get(k,set()))for k in u.keys()|v.keys()),'addedWitnesses':[{'namedPair':list(k),'newTrianglePairs':[list(x)for x in sorted(v[k]-u.get(k,set()))]}for k in v if v[k]-u.get(k,set())],'removedWitnesses':[{'namedPair':list(k),'oldTrianglePairs':[list(x)for x in sorted(u[k]-v.get(k,set()))]}for k in u if u[k]-v.get(k,set())]}
 states.append(r);print(clip,{k:(x['newNamedPairs'],x['addedExactTriangleIDs'],x['removedExactTriangleIDs'])for k,x in r['families'].items()},flush=True)
res={'inputSHA256':prev.sha(B/'candidate-v5.glb'),'candidateSHA256':prev.sha(D/'candidate-mesh-differential.glb'),'scope':'All actual same rest/peak states, only incident to six changed native head domains; 77 unchanged actual native arrays + poses verified exact separately. Strict triangle pair IDs same topology. Not swept continuous motion.','changedDomains':sorted(changed),'actualStates':states,'noNewNamedPairs':all(not x['newNamedPairs']for r in states for x in r['families'].values()),'elapsedSeconds':time.monotonic()-T};(D/'peak-pair-audit.json').write_text(json.dumps(res,indent=2)+'\n');print('done',res['noNewNamedPairs'],res['elapsedSeconds'])
