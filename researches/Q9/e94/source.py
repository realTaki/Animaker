from pathlib import Path
from collections import Counter,defaultdict,deque
import numpy as np,hashlib,json,sys,struct,importlib.util
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path,connected_components
D=Path(__file__).resolve().parent;R=Path('ANIMAKE_LOCAL_PATHS/e94/p001')
P=Path('ANIMAKE_LOCAL_PATHS/e94/p004')
sp=importlib.util.spec_from_file_location('source61',P);s61=importlib.util.module_from_spec(sp);sp.loader.exec_module(s61)
H=lambda x:hashlib.sha256(x).hexdigest();S=lambda p:H(Path(p).read_bytes());digest=lambda x:H(np.ascontiguousarray(x).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,o):
 with Path(p).open('x') as f:json.dump(o,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'source-config.json')
def lock(n):
 for line in (D/n).read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p)==h
def source():
 p,z=s61.source('PC');d=z['d'];W=z['W'];j=z['j'];F=z['F'];raw=p.array(z['pr']['attributes']['POSITION']);nr=p.array(z['pr']['attributes']['NORMAL']);X=raw[z['first']];P=z['rest'][z['first']];assert np.array_equal(raw,X[z['inv']])
 M0=p.world();skin=d['skins'][0];M=np.array([M0[i]for i in skin['joints']])@p.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);W0=W[z['first']].astype(float);j0=j[z['first']].astype(int)
 L=np.einsum('vj,vjab->vab',W0/W0.sum(1,keepdims=True),M[j0]);assert np.isfinite(L).all()and np.all(abs(np.linalg.det(L[:,:3,:3]))>.99)
 assert np.max(np.linalg.norm(np.einsum('vab,vb->va',L[:,:3,:3],X)+L[:,:3,3]-P,axis=1))<1e-9
 joints={d['nodes'][j]['name']:M0[j][:3,3]for j in skin['joints']}
 return p,z,X,P,F,nr,L,joints
def chart(P,F,joints):
 c=cfg()['boundaryFromNativeJoints'];lo=joints[c['lowerA']][1]+c['lowerFraction']*(joints[c['lowerB']][1]-joints[c['lowerA']][1]);hi=joints[c['upper']][1];sel=np.flatnonzero((P[F].mean(1)[:,1]>=lo)&(P[F].mean(1)[:,1]<=hi));gf=F[sel];v=np.unique(gf);I=np.searchsorted(v,gf);assert np.array_equal(v[I],gf)
 edges=defaultdict(list)
 for ti,t in enumerate(I):
  for a,b in zip(t,np.roll(t,-1)):edges[tuple(sorted((int(a),int(b))))].append((int(a),int(b),ti))
 oriented=all(len(xs)==1 or len(xs)==2 and xs[0][:2]==xs[1][:2][::-1]for xs in edges.values());E=np.asarray(sorted(edges),int);A=csr_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(v),len(v)))
 cut=[xs[0][:2]for xs in edges.values()if len(xs)==1];succ={a:b for a,b in cut};pred={b:a for a,b in cut};assert len(succ)==len(pred)==len(cut)and set(succ)==set(pred);left=set(succ);loops=[]
 while left:
  a=min(left);r=[a];b=succ[a]
  while b!=a:assert b in left and b not in r;r.append(b);b=succ[b]
  left-=set(r);loops.append(np.asarray(r,int))
 loops.sort(key=lambda x:-P[v[x],1].mean());top=loops[0];legs=sorted(loops[1:],key=lambda x:-P[v[x],0].mean());loops=[top]+legs
 return {'rawLocalToPhysical':v,'selectedOriginalFaceIDs':sel,'localF':I,'localE':E,'adjacency':A,'loops':loops,'sourceOriented':oriented,'sourceComponentCount':connected_components(A,directed=False,return_labels=False),'sourceEuler':len(v)-len(E)+len(I),'sourcePlaneBoundsM':[float(lo),float(hi)]}
def camera_axes(yaw,pitch):
 y=np.deg2rad(yaw);a=np.deg2rad(pitch);d=np.array([np.sin(y)*np.cos(a),np.sin(a),np.cos(y)*np.cos(a)]);right=np.array([np.cos(y),0,-np.sin(y)]);up=np.cross(d,right);return np.stack([right,up,d])
def visible(P,F,ids,axes,target,span):
 Q=(P-target)@axes.T;T=Q[F];A=T[:,0,:2];B=T[:,1,:2]-A;C=T[:,2,:2]-A;den=B[:,0]*C[:,1]-B[:,1]*C[:,0];lo=T[:,:,:2].min(1);hi=T[:,:,:2].max(1);eps=cfg()['screenBaryTolerance'];area=cfg()['projectedAreaMinM2'];tol=cfg()['depthFrontToleranceM'];res=np.zeros(len(ids),bool);hit=np.full(len(ids),np.nan);near=np.full(len(ids),np.nan);incident_ok=np.zeros(len(ids),bool)
 for i,j in enumerate(ids):
  q=Q[j];xy=q[:2]
  if np.any(abs(xy)>span/2):continue
  cand=np.flatnonzero((abs(den)>area)&np.all(lo-eps<=xy,axis=1)&np.all(hi+eps>=xy,axis=1))
  v=xy-A[cand];u=(v[:,0]*C[cand,1]-v[:,1]*C[cand,0])/den[cand];h=(B[cand,0]*v[:,1]-B[cand,1]*v[:,0])/den[cand];ok=(u>=-eps)&(h>=-eps)&(u+h<=1+eps)
  cand=cand[ok];u=u[ok];h=h[ok]
  if not len(cand):continue
  Z=T[cand,0,2]+u*(T[cand,1,2]-T[cand,0,2])+h*(T[cand,2,2]-T[cand,0,2]);near[i]=Z.max();is_inc=(F[cand]==j).any(1);incident_ok[i]=bool(np.any(is_inc&(abs(Z-q[2])<=tol)))
  if incident_ok[i] and abs(near[i]-q[2])<=tol:res[i]=True;hit[i]=near[i]
 return res,hit,near,incident_ok
