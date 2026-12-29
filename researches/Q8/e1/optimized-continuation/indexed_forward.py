"""Exactly qualified static first-hit reuse only; no fitting or feature changes.
Core matches source-only RecordedCached: original q expression and static-coordinate
bit check, identical tested indexed raster, exact original F order IDs. Fail closed."""
from pathlib import Path
import ctypes as ct
import numpy as np
S=512
D=Path(__file__).resolve().parent
def project(d,c,i):
 return np.ascontiguousarray(d[f'{i}Q']+np.einsum('v,vnd->nd',c,d[f'{i}B'],optimize=False),float)
def bits(a,b):
 return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def empty():
 dep=np.full((S,S),-np.inf);hit=np.full((S,S),-1,np.int32)
 return dep,hit,hit.copy()
class StaticRaster:
 def __init__(self,d):
  self.d=d
  f=ct.CDLL(str(D/'indexed_owner_raster.so')).indexed_owner_raster
  f.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];f.restype=None
  self.f=f;self.static={}
  for i in range(3):
   F=d[f'{i}F'];B=d[f'{i}B'];q=project(d,np.zeros(4),i)
   assert np.isfinite(q).all()and np.isfinite(B).all()
   mobile=np.any(B!=0,axis=(0,2))[F].any(1)
   ids=np.flatnonzero(~mobile).astype(np.int32);moving=np.flatnonzero(mobile).astype(np.int32)
   assert len(ids)+len(moving)==len(F)and np.array_equal(np.sort(np.r_[ids,moving]),np.arange(len(F)))
   vertices=np.unique(F[ids]);a=empty();self.invoke(q,i,a,ids)
   self.static[i]={'a':a,'cache_q':q[vertices].copy(),'vertices':vertices,'moving':moving,'static_count':len(ids),'dynamic_count':len(moving)}
  assert [v['static_count']for v in self.static.values()]==[76079,74720,25354]and [v['dynamic_count']for v in self.static.values()]==[16849,16849,15237]
 def invoke(self,q,i,a,ids):
  assert ids.dtype==np.int32 and ids.flags.c_contiguous
  F=self.d[f'{i}F'];G=self.d[f'{i}G'];dep,hit,z=a;stats=np.zeros(2,np.uint64)
  self.f(S,q.ctypes.data,F.ctypes.data,len(ids),G.ctypes.data,ids.ctypes.data,dep.ctypes.data,hit.ctypes.data,z.ctypes.data,stats.ctypes.data)
  return stats
 def raster(self,c,i):
  # Same approved native coefficient box, no alternate path on invalidity.
  c=np.asarray(c,float);assert c.shape==(4,)and np.isfinite(c).all()and np.all(c>=0)and np.all(c<=1)
  q=project(self.d,c,i);s=self.static[i]
  assert np.isfinite(q).all()and bits(q[s['vertices']],s['cache_q']), 'Static projected points not bit-identical; no fallback'
  a=tuple(x.copy()for x in s['a'])
  self.invoke(q,i,a,s['moving'])
  return a[2]
