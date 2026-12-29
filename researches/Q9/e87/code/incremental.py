"""Exact same native indexed strict predicate, incremental state tied to one immutable original face domain."""
import numpy as np
from radius_bucket_contacts import radius_bucket_exact_with_receipt
def changed_vertices(prev,p):
 if prev.dtype!=np.float64 or p.dtype!=np.float64 or prev.shape!=p.shape:
  raise ValueError('Native source Float64 coordinate identity required')
 return np.any(np.ascontiguousarray(prev).view(np.uint64)!=np.ascontiguousarray(p).view(np.uint64),axis=1)
def degenerate(p,F,selected):
 ids=np.flatnonzero(selected);q=p[F[ids]]
 a=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
 return ids[a<=1e-14].astype(np.int64)
def full(p,F,all_faces):
 _,pairs,rec=radius_bucket_exact_with_receipt(p,F,all_faces);d=degenerate(p,F,all_faces)
 return pairs,d,rec
def merge(a,b):
 # Disjoint original pair IDs: one subset has both faces unchanged, other at least one changed.
 x=np.concatenate((a,b),axis=0)
 if len(x):
  x=x[np.lexsort((x[:,1],x[:,0]))]
  if len(x)>1 and np.any(np.all(x[1:]==x[:-1],axis=1)):raise ValueError('Duplicate filtered original pair')
 return x
class Incremental:
 def __init__(self,F):
  self.F=np.ascontiguousarray(F).copy();self.F.flags.writeable=False;self.all=np.ones(len(F),bool)
  self.prev=None;self.pairs=None;self.deg=None
 def step(self,p):
  if p.dtype!=np.float64 or p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('Actual finite raw Float64 source pose required')
  if self.prev is None:
   z,d,rec=full(p,self.F,self.all);self.prev=p.copy();self.pairs=z;self.deg=d
   return z,d,{'firstFull':True,'changedV':len(p),'changedT':len(self.F),'unchangedRetainedPairs':0,'recomputedPairs':len(z),'rawNeighborOccurrences':rec['rawNeighborOccurrences'],'originalStrictPredicateCalls':1}
  cv=changed_vertices(self.prev,p);ct=cv[self.F].any(1)
  prev=self.pairs
  if ct.any():
   keep=~ct[prev[:,0]]&~ct[prev[:,1]];retained=prev[keep]
   _,new,rec=radius_bucket_exact_with_receipt(p,self.F,ct)
   if not np.all(ct[new[:,0]]|ct[new[:,1]]):raise ValueError('Contact outside exact changed original face selection')
   z=merge(retained,new);d=np.sort(np.concatenate((self.deg[~ct[self.deg]],degenerate(p,self.F,ct))))
   if len(d)>1 and np.any(d[1:]==d[:-1]):raise ValueError('Duplicate degenerate face identity')
   raw=rec['rawNeighborOccurrences'];np0=len(new);nr=len(retained);calls=1
  else:
   z=prev.copy();d=self.deg.copy();raw=0;np0=0;nr=len(prev);calls=0
  self.prev=p.copy();self.pairs=z;self.deg=d
  return z,d,{'firstFull':False,'changedV':int(cv.sum()),'changedT':int(ct.sum()),'unchangedRetainedPairs':nr,'recomputedPairs':np0,'rawNeighborOccurrences':raw,'originalStrictPredicateCalls':calls}
