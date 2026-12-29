from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib,sys,importlib.util
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;R=Path('ANIMAKE_LOCAL_PATHS/e83/p001');SRC={'Willow':(R/'dist/willow/willow-wardrobe.glb','3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'),'Pilot':(R/'dist/pilot/anime-pilot.glb','debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede')}
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
BATCH=R/'researches/Q9/e66/equivalent_batched_crossing.py';sp=importlib.util.spec_from_file_location('eqbatch',BATCH);b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
H=lambda x:hashlib.sha256(x).hexdigest();S=lambda p:H(Path(p).read_bytes());digest=lambda x:H(np.ascontiguousarray(x).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'config.json')
def closed_topology(P,F):
 s=cfg()['sourceQual'];e0=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E,iv,c=np.unique(np.sort(e0,axis=1),axis=0,return_inverse=True,return_counts=True);sign=np.bincount(iv,weights=np.where(e0[:,0]<e0[:,1],1,-1))
 T=P[F];ar=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);center=P.mean(0);t=T-center;vol=float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
 link=[defaultdict(set)for _ in P]
 for f in F:
  for k,i in enumerate(f):
   j=int(f[(k+1)%3]);z=int(f[(k+2)%3]);link[int(i)][j].add(z);link[int(i)][z].add(j)
 bad=0
 for g in link:
  if not g or any(len(x)!=2 for x in g.values()):bad+=1;continue
  a=next(iter(g));seen={a};todo=[a]
  while todo:
   for n in g[todo.pop()]:
    if n not in seen:seen.add(n);todo.append(n)
  bad+=len(seen)!=len(g)
 return {'V':len(P),'T':len(F),'E':len(E),'Euler':len(P)-len(E)+len(F),'actualBoundaryEdges':int((c==1).sum()),'actualNonmanifoldEdges':int((c>2).sum()),'actualSameDirectedPairs':int(((c==2)&(sign!=0)).sum()),'actualDuplicateFaces':len(F)-len(np.unique(np.sort(F,axis=1),axis=0)),'actualBadVertexLinkCount':int(bad),'actualDegenerate3DTriangles':int((ar<=s['minSourceTriangleTwiceAreaM2']).sum()),'actualSignedVolumeM3':vol,'actualMinimumTwiceAreaM2':float(ar.min())}
def components(role,m,requested):
 result={}
 for node,pi,name,p in m.surfaces():
  if name not in requested:continue
  P=m.array(p['attributes']['POSITION']);F=m.array(p['indices']).astype(int).reshape(-1,3);X,first,inv=np.unique(P,axis=0,return_index=True,return_inverse=True);G=inv[F];e0=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);ef=np.tile(np.arange(len(F)),3);E,ix,iv,c=np.unique(np.sort(e0,axis=1),axis=0,return_index=True,return_inverse=True,return_counts=True)
  graph=csr_matrix((np.ones(len(ef)),(ef,ef[ix][iv])),shape=(len(F),)*2);n,labels=connected_components(graph,directed=False)
  for cid in requested[name]:
   fs=np.flatnonzero(labels==cid);assert len(fs);u=np.unique(G[fs]);mp=np.full(len(X),-1,int);mp[u]=np.arange(len(u));I=mp[G[fs]];assert np.array_equal(u[I],G[fs])
   raw=np.flatnonzero(np.isin(inv,u));t=closed_topology(X[u],I);ok=t['actualBoundaryEdges']==t['actualNonmanifoldEdges']==t['actualSameDirectedPairs']==t['actualDuplicateFaces']==t['actualBadVertexLinkCount']==t['actualDegenerate3DTriangles']==0 and abs(t['actualSignedVolumeM3'])>cfg()['sourceQual']['minAbsComponentVolumeM3']
   result[(name,cid)]={'node':node,'part':name,'cid':cid,'Praw':X[u],'F':I,'sourceFaceIDs':fs,'originalPhysicalIDs':u,'rawFirstIDs':first[u],'rawGroupIDs':raw,'rawGroupToLocal':mp[inv[raw]],'topology':t,'qualifiedTopology':ok}
 assert set(result)=={(k,i)for k,v in requested.items()for i in v}
 return result
def state(g,c,z):
 parts={p.name:p for p in g.parts(clip=c['clip'],time=c['time'])};out={}
 for key,v in z.items():
  p=parts[v['part']];P=p.points[v['rawFirstIDs']];gap=float(np.linalg.norm(p.points[v['rawGroupIDs']]-P[v['rawGroupToLocal']],axis=1).max());I=v['F'];T=P[I];ar=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);center=P.mean(0);t=T-center;vol=float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
  q=cfg()['sourceQual'];geomok=np.isfinite(P).all()and gap<=q['maxNativeRawDuplicatePoseGapM']and ar.min()>q['minSourceTriangleTwiceAreaM2']and abs(vol)>q['minAbsComponentVolumeM3']and v['qualifiedTopology']
  self0=b.exact_batch(P,I,np.ones(len(I),bool))if geomok else None
  out[key]={'P':P,'actualRawDuplicateGapM':gap,'actualPosedMinimumTwiceAreaM2':float(ar.min()),'actualPosedSignedVolumeM3':vol,'actualSourceProperSelfPairCount':len(self0)if self0 is not None else None,'eligibleSourceClosedPose':bool(geomok and len(self0)==0)if self0 is not None else False}
 return out
def sample(P,sourceIDs,n):
 if len(P)<n:return None
 assert np.all(np.diff(sourceIDs)>0)
 count=len(P);chosen=[0];d=np.linalg.norm(P-P[0],axis=1);d[0]=-1
 for _ in range(n-1):
  i=int(np.argmax(d));assert d[i]>=0;chosen.append(i);d=np.minimum(d,np.linalg.norm(P-P[i],axis=1));d[chosen]=-1
 return np.asarray(chosen,int)
def min_dist(q,t):
 a,b,c=t.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;valid=den>1e-28
 u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=valid);inside=valid&(u>=0)&(v>=0)&(u+v<=1);r=w-u[:,None]*e-v[:,None]*f;dist=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in ((a,b),(b,c),(c,a)):
  e=y-x;z=q-x;norm=np.einsum('ij,ij->i',e,e);g=np.divide(np.einsum('ij,ij->i',z,e),norm,out=np.zeros_like(norm),where=norm>1e-28);z=z-np.clip(g,0,1)[:,None]*e;dist=np.minimum(dist,np.einsum('ij,ij->i',z,z))
 return float(np.sqrt(dist.min()))
def winding(q,t):
 x=t-q;a,b,c=x.transpose(1,0,2);A=np.linalg.norm(a,axis=1);B=np.linalg.norm(b,axis=1);C=np.linalg.norm(c,axis=1);num=np.einsum('ij,ij->i',a,np.cross(b,c));den=A*B*C+np.einsum('ij,ij->i',a,b)*C+np.einsum('ij,ij->i',b,c)*A+np.einsum('ij,ij->i',c,a)*B
 return float(np.arctan2(num,den).sum()/(2*np.pi))
def reference(points,outer,Pidx):
 t=outer[Pidx];c=cfg()['sourceQual'];out=[]
 for p in points:
  dist=min_dist(p,t)
  if dist<=c['nearSurfaceAbstainM']:out.append({'label':'unknown','actualNearestTriangleDistanceM':dist,'actualWindingNumber':None});continue
  w=winding(p,t);ok=np.isfinite(w)
  label='inside'if ok and abs(abs(w)-1)<=c['windingIntegerTolerance']else 'outside'if ok and abs(w)<=c['windingIntegerTolerance']else 'unknown'
  out.append({'label':label,'actualNearestTriangleDistanceM':dist,'actualWindingNumber':w if ok else None})
 return out
def cross(o,i,P,Q):
 return b.cross_batch(P,o['F'],Q,i['F'],selected_a=np.ones(len(o['F']),bool),selected_b=np.ones(len(i['F']),bool))
