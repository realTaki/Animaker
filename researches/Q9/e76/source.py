from collections import defaultdict,Counter
from pathlib import Path
import json,hashlib,sys,importlib.util
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');SRC=R/'dist/willow/willow-wardrobe.glb';EXPECT='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,KIND,WIDTH
from strict_crossing_gate import exact
BATCH=R/'researches/Q9/e66/equivalent_batched_crossing.py';sp=importlib.util.spec_from_file_location('eqbatch',BATCH);b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
H=lambda x:hashlib.sha256(x).hexdigest();S=lambda p:H(Path(p).read_bytes());digest=lambda x:H(np.ascontiguousarray(x).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'config.json')
def topo(P,F):
 E0=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E,iv,c=np.unique(np.sort(E0,axis=1),axis=0,return_inverse=True,return_counts=True);sign=np.bincount(iv,weights=np.where(E0[:,0]<E0[:,1],1,-1));used=np.unique(F);T=P[F];area=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)
 graph=csr_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(P),len(P)));n,lab=connected_components(graph[used][:,used],directed=False)
 return {'V':len(used),'T':len(F),'E':len(E),'Euler':len(used)-len(E)+len(F),'components':int(n),'boundary':int((c==1).sum()),'nonmanifold':int((c>2).sum()),'sameDirected':int(((c==2)&(sign!=0)).sum()),'duplicateTriangles':len(F)-len(np.unique(np.sort(F,axis=1),axis=0)),'degenerate':int((area<=cfg()['guards']['minTwiceAreaM2']).sum()),'minimumTwiceAreaM2':float(area.min())},E,c
def raw(g,aid):
 x=g.doc['accessors'][aid];assert 'sparse'not in x and not x.get('normalized',False)
 return g._raw(x['bufferView'],x.get('byteOffset',0),x['count'],KIND[x['componentType']],WIDTH[x['type']])
def source():
 assert S(SRC)==EXPECT;c=cfg();m=PosedGLB(SRC);d=m.doc;n,pi,name,p=next(x for x in m.surfaces()if x[0]==c['sourceNodeID'])
 assert pi==0 and name==c['sourceName'] and sum(x.get('mesh')==d['nodes'][n]['mesh']for x in d['nodes'])==1
 assert set(p)=={'mode','attributes','targets','indices','material'} and p['mode']==4
 at=p['attributes'];assert set(at)=={'POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0','COLOR_0'}
 orig={k:raw(m,i)for k,i in at.items()};assert all(np.isfinite(z).all()for z in orig.values())
 P=orig['POSITION'].astype(float);F=raw(m,p['indices']).astype(int).reshape(-1,3)
 assert len(P)==len(np.unique(P,axis=0))==12362 and len(F)==24384 and np.array_equal(F,m.triangles(name,p))
 names=m.morph_names(n);assert names==['Joy','Blink','ClosedSmile','CalmGaze'] and all(set(x)=={'POSITION','NORMAL'}for x in p['targets'])
 M=np.asarray([raw(m,x['POSITION']).astype(float)for x in p['targets']]);MN=np.asarray([raw(m,x['NORMAL']).astype(float)for x in p['targets']]);assert M.shape==MN.shape==(4,len(P),3)and np.isfinite(M).all()and np.isfinite(MN).all()
 skin=d['skins'][d['nodes'][n]['skin']];j=orig['JOINTS_0'].astype(int);w=orig['WEIGHTS_0'].astype(float);assert np.all(w>=0)and w.sum(1).min()>0 and j.min()>=0 and j.max()<len(skin['joints'])
 W=np.zeros((len(P),len(skin['joints'])))
 for k in range(4):np.add.at(W,(np.arange(len(P)),j[:,k]),w[:,k])
 W/=W.sum(1,keepdims=True)
 t,E,c0=topo(P,F);bd=E[c0==1];nb=defaultdict(list)
 for i,j0 in bd:nb[int(i)].append(int(j0));nb[int(j0)].append(int(i))
 assert all(len(x)==2 for x in nb.values())
 loops=[];seen=set()
 for first in sorted(nb):
  if first in seen:continue
  loop=[first];seen.add(first);prev=-1;cur=first
  while True:
   j0=min(x for x in nb[cur]if x!=prev)
   if j0==first:break
   assert j0 not in seen;loop.append(j0);seen.add(j0);prev,cur=cur,j0
  loops.append(loop)
 assert sorted(map(len,loops))==[72,72,72,128]
 lock=np.zeros(len(P),bool);lock[bd.ravel()]=True;counts=[int(lock.sum())]
 for _ in range(c['haloRings']):lock[E[lock[E].any(1)].ravel()]=True;counts.append(int(lock.sum()))
 fullLocked=lock[F].all(1);partial=lock[F].any(1)
 return m,{'node':n,'P':P,'F':F,'at':orig,'prim':p,'M':M,'MN':MN,'W':W,'topo':t,'E':E,'edgeCounts':c0,'bd':bd,'loops':loops,'locked':lock,'lockCounts':counts,'allCornerLockedFaces':fullLocked,'anyCornerLockedFaces':partial,'names':names}
def native(g,c):
 p=g.parts(clip=c['clip'],time=c['time'],morphs=c['morphs']);h=[x for x in p if x.name==cfg()['sourceName']];assert len(h)==1
 return h[0],p
def contacts(P,F,parts,name):
 import time
 t0=time.perf_counter();sel=np.ones(len(F),bool);lo=P.min(0);hi=P.max(0);q=[];g=[];owner=[];faces=[];off=0;tested=[]
 pairs={'self':b.exact_batch(P,F,sel).tolist()}
 for p in parts:
  if p.name==name:continue
  if np.any(p.points.max(0)<lo)or np.any(p.points.min(0)>hi):continue
  T=p.points[p.triangles];mask=((T.max(1)>=lo)&(T.min(1)<=hi)).all(1);ii=np.flatnonzero(mask)
  if not len(ii):continue
  k=len(tested);tested.append((p.name,len(ii)));q.append(p.points);g.append(p.triangles[ii]+off);off+=len(p.points);owner.extend([k]*len(ii));faces.extend(ii.tolist())
 if q:
  Q=np.concatenate(q);G=np.concatenate(g);O=np.asarray(owner);I=np.asarray(faces)
  r=b.cross_batch(P,F,Q,G,selected_a=sel,selected_b=np.ones(len(G),bool))
  for k,(n,_)in enumerate(tested):
   x=r[O[r[:,1]]==k];p=np.column_stack((x[:,0],I[x[:,1]]));p=np.asarray(sorted(map(tuple,p.tolist())),int).reshape(-1,2)
   if len(p):pairs[n]=p.tolist()
 return pairs,tested,time.perf_counter()-t0
