from pathlib import Path
import os,sys,time,math,collections,struct,zlib,hashlib,json,zipfile
import numpy as np
from scipy.spatial import cKDTree
D=Path(os.environ['ANIMAKE_DONOR_WORK']).resolve()
sys.path.insert(0,os.environ['ANIMAKE_FBX_HELPERS'])
from donor_probe import FBX,text,patch_assets,raw_zip,mesh_data,components
def sha(x):return hashlib.sha256(x).hexdigest()
def edge(a,b):return tuple(sorted((int(a),int(b))))
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def load(name):
 raw=patch_assets()[0]['PC_akane.fbx'] if name=='Akane' else raw_zip('Sick_v1.1.zip','Sick.fbx')
 fb=FBX(raw);g=mesh_data(raw)['Body'];objs={q.props[0]:q for q in fb.tree('Objects').kids if q.props and isinstance(q.props[0],int)}
 body=next(q for q in objs.values() if q.name=='Geometry' and text(q.props[2])=='Mesh' and len(q.value('Vertices'))//3==len(g['P']))
 inc=collections.defaultdict(list)
 for c in fb.tree('Connections').kids:
  if c.name=='C' and len(c.props)>=3:inc[c.props[2]].append(c.props[1])
 def children(k,t,sub):return [objs[x]for x in inc[k]if x in objs and objs[x].name==t and text(objs[x].props[2])==sub]
 blend=children(body.props[0],'Deformer','BlendShape')
 sh=[]
 for m in blend:
  for ch in children(m.props[0],'Deformer','BlendShapeChannel'):
   st=children(ch.props[0],'Geometry','Shape');assert len(st)==1
   sh.extend(st)
 sk=[k for s in children(body.props[0],'Deformer','Skin')for k in children(s.props[0],'Deformer','Cluster')]
 nr=len(g['P']);delta=np.zeros((nr,len(sh),6),float)
 for i,s in enumerate(sh):
  v=s.value('Vertices');ix=s.value('Indexes');n=s.value('Normals')
  assert len(ix)*3==len(v)==len(n)
  delta[ix,i,:3]=v.reshape(-1,3);delta[ix,i,3:]=n.reshape(-1,3)
 wei=np.zeros((nr,len(sk)))
 for i,s in enumerate(sk):
  ix=s.value('Indexes');v=s.value('Weights')
  if ix is not None:wei[ix,i]=v
 F=g['F'];nc=sum(map(len,F));corners=[];st=0
 for f in F:corners.append(np.arange(st,st+len(f)));st+=len(f)
 ci={};cv={}
 for layer,key,val,k in [('LayerElementNormal','NormalsIndex','Normals',3),('LayerElementColor','ColorIndex','Colors',4),('LayerElementUV','UVIndex','UV',2)]:
  x=body.first(layer);assert text(x.value('MappingInformationType'))=='ByPolygonVertex' and text(x.value('ReferenceInformationType'))=='IndexToDirect'
  ci[key]=x.value(key);assert len(ci[key])==nc
  cv[key]=x.value(val).reshape(-1,k)[ci[key]]
 m=body.first('LayerElementMaterial').value('Materials');assert len(m)==len(F)
 E=body.value('Edges');pi=body.value('PolygonVertexIndex');v=np.where(pi<0,-pi-1,pi);nex=np.arange(len(pi))+1;nex[np.flatnonzero(pi<0)]=np.r_[0,np.flatnonzero(pi<0)[:-1]+1]
 ec=body.first('LayerElementEdgeCrease').value('EdgeCrease')
 crease={edge(v[i],v[nex[i]]):float(k)for i,k in zip(E,ec)};assert len(crease)==len(E)
 return dict(name=name,raw=raw,fb=fb,g=g,body=body,sh=sh,sk=sk,delta=delta,wei=wei,F=F,corners=corners,ci=ci,cv=cv,mat=m,crease=crease)
def ear_clip(ids,xy,sign):
 # Simple-polygon ear clipping preserving every original boundary vertex including collinear runs.
 rr=list(range(len(ids)));out=[]
 while len(rr)>3:
  poss=[]
  for k,v in enumerate(rr):
   a,c=rr[k-1],rr[(k+1)%len(rr)];area=sign*cross(xy[v]-xy[a],xy[c]-xy[a])
   if area<=1e-14:continue
   # require remaining loop still nonzero and diagonal not passing through any other boundary vertex
   j=[u for u in rr if u not in [a,v,c]]
   # An ear is interior iff no other surviving boundary vertex lies in the triangle.
   if any(min(sign*cross(xy[v]-xy[a],xy[u]-xy[a]),sign*cross(xy[c]-xy[v],xy[u]-xy[v]),sign*cross(xy[a]-xy[c],xy[u]-xy[c]))>=-1e-14 for u in j):continue
   poss.append((area,k,a,v,c))
  if not poss:return None
  _,k,a,v,c=max(poss)
  out.append([ids[a],ids[v],ids[c]]);rr.pop(k)
 a,v,c=rr
 if sign*cross(xy[v]-xy[a],xy[c]-xy[a])<=1e-14:return None
 out.append([ids[a],ids[v],ids[c]])
 return out
def plan(a):
 g=a['g'];P=g['P'];F=a['F'];cs=a['corners'];C=components(P,F)
 rawFF=collections.defaultdict(list);boundary={};FS=collections.defaultdict(list)
 for i,f in enumerate(F):
  for u in f:FS[int(u)].append(i)
  for u,v in zip(f,np.roll(f,-1)):rawFF[edge(u,v)].append(i)
 bd=set(x for k,ff in rawFF.items() if len(ff)!=2 for x in k)
 used_faces=set();patches=[];selected=[]
 cids={int(v):i for i,c in enumerate(C)for v in c['rawVIndices']}
 diag=collections.Counter()
 for comp,c in enumerate(C):
  if comp==0:continue # entire true skull unmodified
  V=c['rawVIndices'];q=P[V];center=q.mean(0);_,s,B=np.linalg.svd(q-center,full_matrices=False)
  if len(s)!=3 or s[-1]/np.sqrt(len(V))>1e-6:continue
  # planar actual geometry; do not optimize peripheral skin ears/separate lip contours.
  if c['tri']<8 or c['boundaryEdges']==0:continue
  selected.append(comp)
  xy=(P-center)@B[:2].T
  for v in sorted(map(int,V)):
   if v in bd:diag['boundary']+=1;continue
   fids=FS[v]
   if any(i in used_faces for i in fids):diag['overlap']+=1;continue
   if len(fids)<3:continue
   if any(a['mat'][i]!=a['mat'][fids[0]] for i in fids):diag['material']+=1;continue
   allV=np.unique(np.concatenate([F[i]for i in fids]))
   if any(a['crease'][edge(u,w)]>1e-9 for i in fids for u,w in zip(F[i],np.roll(F[i],-1))):diag['crease']+=1;continue
   if np.max(np.abs(a['wei'][allV]-a['wei'][allV[0]]))>1e-10:diag['weight']+=1;continue
   de=collections.Counter((int(u),int(w))for i in fids for u,w in zip(F[i],np.roll(F[i],-1)))
   border=[(u,w)for u,w in de if de[w,u]==0]
   if not border or len({u for u,w in border})!=len(border) or len({w for u,w in border})!=len(border) or any(v in e for e in border):diag['fan']+=1;continue
   nxt=dict(border);loop=[min(nxt)]
   while nxt[loop[-1]]!=loop[0]:
    n=nxt[loop[-1]]
    if n in loop:break
    loop.append(n)
   if len(loop)!=len(border) or len(set(loop))!=len(allV)-1:diag['fan']+=1;continue
   Q=xy[loop];e=np.roll(Q,-1,axis=0)-Q;sgn=np.sign(np.sum(cross(Q,np.roll(Q,-1,axis=0))))
   if sgn==0:diag['invalid_orientation']+=1;continue
   # Original fan is allowed concave, but must have a simple edge cycle (no transverse crossings or overlaps).
   def bad_edge(i,j):
    a0,b0=Q[i],Q[(i+1)%len(Q)];c0,d0=Q[j],Q[(j+1)%len(Q)]
    if np.any(np.maximum(np.minimum(a0,b0),np.minimum(c0,d0))>np.minimum(np.maximum(a0,b0),np.maximum(c0,d0))+1e-12):return False
    t0=cross(b0-a0,c0-a0);t1=cross(b0-a0,d0-a0);t2=cross(d0-c0,a0-c0);t3=cross(d0-c0,b0-c0)
    return ((t0*t1<=0) and (t2*t3<=0))
   if any(bad_edge(i,j) for i in range(len(Q)) for j in range(i+2,len(Q)) if not(i==0 and j==len(Q)-1)):diag['nonsimple']+=1;continue
   # Affine fields in plane: inspect ALL original vertices and corners, not just removed row.
   X=xy[allV];m=X.mean(0);sig=np.max(np.linalg.norm(X-m,axis=1));X=np.c_[(X-m)/sig,np.ones(len(X))]
   if np.linalg.matrix_rank(X)<3:diag['rank']+=1;continue
   pinv=np.linalg.pinv(X);project=X@pinv
   err=lambda x:x-project@x
   ge=float(np.linalg.norm(err(P[allV]),axis=1).max())
   md=a['delta'][allV]
   dp=err(md[:,:,:3].reshape(len(allV),-1)).reshape(len(allV),len(a['sh']),3)
   dn=err(md[:,:,3:].reshape(len(allV),-1)).reshape(len(allV),len(a['sh']),3)
   pmax=np.linalg.norm(dp,axis=2).max(axis=0);nmax=np.abs(dn).max(axis=(0,2))
   if ge>1e-7 or pmax.max(initial=0)>1e-7 or pmax.sum()+ge>5e-7 or nmax.max(initial=0)>1e-6 or nmax.sum()>5e-6:diag['morph_or_geo']+=1;continue
   byV=collections.defaultdict(list)
   for i in fids:
    for u,j in zip(F[i],cs[i]):byV[int(u)].append(int(j))
   rep={u:min(lst)for u,lst in byV.items()}
   cErr={}
   for key,attr in a['cv'].items():
    ce=max(float(np.max(abs(attr[ids]-attr[ids[0]])))for ids in byV.values())
    ae=float(np.max(abs(err(attr[[rep[int(u)]for u in allV]]))))
    cErr[key]=max(ae,ce)
   if max(cErr.values())>1e-6:diag['uv_normal_or_color']+=1;continue
   tris=ear_clip(loop,Q,sgn)
   if tris is None or len(tris)!=sum(len(F[i])-2 for i in fids)-2:diag['triangulation']+=1;continue
   # Original triangle fan must have consistent nondegenerate projected direction, and total new/old area exactly equal.
   old=[(f[0],f[j],f[j+1])for i in fids for f in [F[i]]for j in range(1,len(f)-1)]
   ar=lambda tt:sgn*cross(xy[np.array(tt)[:,1]]-xy[np.array(tt)[:,0]],xy[np.array(tt)[:,2]]-xy[np.array(tt)[:,0]])
   ar0,ar1=ar(old),ar(tris)
   if min(ar0.min(),ar1.min())<=1e-14 or abs(ar0.sum()-ar1.sum())>1e-12:diag['area']+=1;continue
   # All native one-channel peaks must keep the patch's geometry locally equivalent; no hidden fold introduced.
   # Proof affine plus exact boundary, for each recorded morph deformation. Bound max residual.
   # Source triangle-level vector normals at all peaks are checked later on final selected patches.
   patches.append(dict(comp=comp,removedV=v,oldFaces=fids,boundary=loop,newFaces=tris,newCorners=[[rep[u]for u in t]for t in tris],geometryErrorM=ge,morphPmaxM=float(pmax.max(initial=0)),sumMorphErrorM=float(pmax.sum()+ge),sumMorphNormalError=float(nmax.sum()),cornerErr=cErr))
   used_faces.update(fids);diag['accepted']+=1
 print(a['name'],'eligible components',selected,'diag',diag,'T saved',2*len(patches),'patch components',collections.Counter(q['comp']for q in patches),flush=True)
 return patches,dict(diag)
if __name__=='__main__':
 for name in sys.argv[1:]:
  a=load(name);p,d=plan(a)
  out=Path(name.lower()+'-plan.json')
  out.write_text(json.dumps({'sourceSHA':sha(a['raw']),'patches':p,'diagnosis':d},indent=2,default=lambda q:q.item())+'\n')
