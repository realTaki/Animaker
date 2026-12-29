"""Conservative actual endpoint linear-trajectory AABB candidate pairs; stable native physical IDs."""
import numpy as np
from scipy.spatial import cKDTree
def swept_candidates(P0,P1,F,selected):
 T0=P0[F];T1=P1[F];lo=np.minimum(T0.min(1),T1.min(1));hi=np.maximum(T0.max(1),T1.max(1))
 # Exact union endpoint vertex bounds enclose linearly interpolated triangle vertices.
 cent=.5*(lo+hi);rad=np.linalg.norm(.5*(hi-lo),axis=1);tree=cKDTree(cent);rmax=float(rad.max());pairs=set()
 for i in np.flatnonzero(selected):
  ids=np.asarray(tree.query_ball_point(cent[i],rad[i]+rmax+1e-12),int)
  keep=(ids!=i)&(np.linalg.norm(cent[ids]-cent[i],axis=1)<=rad[ids]+rad[i]+1e-12)
  keep&=((hi[ids]>=lo[i])&(lo[ids]<=hi[i])).all(1);ids=ids[keep]
  if not len(ids):continue
  touch=(F[ids,:,None]==F[i][None,None,:]).any(axis=(1,2))
  pairs.update((min(int(i),int(j)),max(int(i),int(j)))for j in ids[~touch])
 return np.asarray(sorted(pairs),'<i8').reshape(-1,2)
