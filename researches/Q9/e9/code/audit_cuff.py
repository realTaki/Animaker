"""Actual common directed cuff and true adjacent-band normals on stored native poses, no fit."""
import collections,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;O=R/'evaluation'
def E(F):
 d=collections.defaultdict(list)
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):d[tuple(sorted((int(a),int(b))))].append(i)
 return d
def norm(P,F):
 t=P[F];g=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-20)
def hist(x):return dict(count=len(x),p50Deg=float(np.median(x)),p95Deg=float(np.quantile(x,.95)),maxDeg=float(np.max(x)))
def main():
 src=np.load(R/'source'/'hand-private.npz');P,F,cu=src['P'],src['I'],src['cuff'];d=np.load(O/'posed-private.npz');f=json.load(open(R/'candidate'/'freeze.json'));sf=E(F);rows={}
 for a in 'AB':
  C=np.load(R/'candidate'/f'{a}-physical-private.npz');Q,G=C['P'],C['I'];mp={tuple(Q[i].tolist()):int(i)for i in C['cuff']};mapped=np.asarray([mp[tuple(P[i].tolist())] for i in cu]);assert np.array_equal(Q[mapped],P[cu])
  ge=E(G);sids=[];ids=[]
  for (i,j),(u,v) in zip(zip(cu,np.roll(cu,-1)),zip(mapped,np.roll(mapped,-1))):
   x=sf[tuple(sorted((int(i),int(j))))];y=ge[tuple(sorted((int(u),int(v))))];assert len(x)==len(y)==1;sids.append(x[0]);ids.append(y[0])
  rr={}
  for name in ('bind','Jump_Loop','Sprint_Loop','Idle_Glove','Shot'):
   S=d[f'source_{name}_P'];B=d[f'{a}_{name}_P'];N=norm(S,F);M=norm(B,G);A=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',N[sids],M[ids]),-1,1)))
   def nb(E0,faces,N0,face_ids):
    adj=[]
    for i in set(face_ids):
     f0=faces[i]
     for u,v in zip(f0,np.roll(f0,-1)):
      e=E0[tuple(sorted((int(u),int(v))))]
      if len(e)==2:adj.append(float(np.rad2deg(np.arccos(np.clip(N0[e[0]]@N0[e[1]],-1,1)))))
    return hist(adj)
   rr[name]=dict(sourceAdjacentNormalDifference=hist(A),actualSourceNextBand=nb(sf,F,N,sids),actualCandidateNextBand=nb(ge,G,M,ids),sameSourceCuffPoseMaxMm=float(np.linalg.norm(S[cu]-B[mapped],axis=1).max()*1000))
  rows[a]=rr
 (O/'cuff-readback.json').write_text(json.dumps(dict(scope='Same actual directed 130 source boundary edges, adjacent physical normal angle to source and next-band dihedral in stored actual poses; no posthoc threshold or source/render-normal substitution.',freezeSHA256=hashlib.sha256((R/'candidate'/'freeze.json').read_bytes()).hexdigest(),rows=rows),indent=2));print({a:rows[a]['bind']for a in rows})
if __name__=='__main__':main()
