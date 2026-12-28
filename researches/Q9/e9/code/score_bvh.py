"""Actual source/arm identical-area true nearest surface and deformation field on frozen bind/held poses."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tree(P,F):return BVHTree.FromPolygons(P.tolist(),F.tolist(),all_triangles=True)
def sam(P,F,seed,ct=6000):
 rng=np.random.default_rng(seed);T=P[F];a=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);i=rng.choice(len(F),ct,p=a/a.sum());u=np.sqrt(rng.random(ct));v=rng.random(ct);w=np.c_[1-u,u*(1-v),u*v];return i,w,np.einsum('ni,nij->nj',w,T[i])
def stat(v):return dict(rmsMm=float(np.sqrt(np.mean(v*v))*1000),p95Mm=float(np.quantile(v,.95)*1000),maxMm=float(np.max(v)*1000))
def query(T,X):
 y=[];i=[]
 for q in X:
  x,n,j,d=T.find_nearest(Vector(q.tolist()));assert j is not None;y.append(x[:]);i.append(j)
 return np.asarray(y),np.asarray(i,int)
def bary(X,T):
 a,b,c=T[:,0],T[:,1],T[:,2];v=b-a;w=c-a;r=X-a;vv=np.einsum('ij,ij->i',v,v);ww=np.einsum('ij,ij->i',w,w);vw=np.einsum('ij,ij->i',v,w);vr=np.einsum('ij,ij->i',v,r);wr=np.einsum('ij,ij->i',w,r);den=vv*ww-vw*vw;assert np.all(den>1e-25);u=(ww*vr-vw*wr)/den;v=(vv*wr-vw*vr)/den;k=np.clip(np.c_[1-u-v,u,v],0,1);return k/k.sum(1,keepdims=True)
def main():
 f=json.load(open(R/'candidate'/'freeze.json'));assert all(sha(R/k)==v for k,v in f['files'].items())
 D=np.load(R/'evaluation'/'posed-private.npz');p=json.load(open(R/'prospective-plan.json'));src=D['source_bind_P'];sf=D['source_I'];i,sw,S=sam(src,sf,14009);rows={}
 for a in 'AB':
  P=D[f'{a}_bind_P'];F=D[f'{a}_I'];Y,ii=query(tree(P,F),S);bw=bary(Y,P[F[ii]])
  rr={}
  for j0,k in enumerate(['bind']+[x['clip'] for x in p['actualHeldPoses']]):
   V=D[f'{a}_{k}_P'];Q=D[f'source_{k}_P'];_,_,x=sam(V,F,1600+j0);_,_,y=sam(Q,sf,1800+j0)
   ds=np.linalg.norm(query(tree(Q,sf),x)[0]-x,axis=1);da=np.linalg.norm(query(tree(V,F),y)[0]-y,axis=1)
   s0=stat(ds);s1=stat(da);sym=float(np.sqrt((np.mean(ds*ds)+np.mean(da*da))/2)*1000)
   vv=np.einsum('ni,nij->nj',bw,V[F[ii]])-np.einsum('ni,nij->nj',bw,P[F[ii]]);vv0=np.einsum('ni,nij->nj',sw,Q[sf[i]])-S;motion=stat(np.linalg.norm(vv-vv0,axis=1))
   rr[k]=dict(candidateToSource=s0,sourceToCandidate=s1,symmetricRMSMm=sym,displacementField=motion,surfaceSamplePerDirection=6000)
   print(a,k,sym,motion['rmsMm'],flush=True)
  rows[a]=rr
 a,b=rows['A'],rows['B'];held=[x['clip'] for x in p['actualHeldPoses']]
 rest= b['bind']['symmetricRMSMm']<=1.5 and b['bind']['symmetricRMSMm']<=a['bind']['symmetricRMSMm']+1. and max(b['bind']['candidateToSource']['p95Mm'],b['bind']['sourceToCandidate']['p95Mm'])<=3.
 motion=np.mean([b[k]['displacementField']['rmsMm'] for k in held])<=np.mean([a[k]['displacementField']['rmsMm'] for k in held])+.8 and all(b[k]['displacementField']['rmsMm']<=a[k]['displacementField']['rmsMm']+1.5 and b[k]['symmetricRMSMm']<=2.5 for k in held)
 (R/'evaluation'/'bvh.json').write_text(json.dumps(dict(freezeSHA256=sha(R/'candidate'/'freeze.json'),arms=rows,restShapeGate=bool(rest),heldMotionGate=bool(motion)),indent=2));print('BIND',rest,'HELD',motion,flush=True)
if __name__=='__main__':main()
