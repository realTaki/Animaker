"""Actual original selected lower-leg physical strict pairs with full original native owner context."""
from pathlib import Path
import sys,json
import numpy as np
from importlib import import_module
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
gate=import_module('equivalent-batched-crossing')
z=np.load(D/'private-lowerleg-domain.npz');I=z['I'];first=z['first'];ix=z['ix'];selected=z['selected']
def context(parts):
 leg=parts['Legs/0'];Q=leg.points[first];dup=float(np.linalg.norm(leg.points-Q[ix],axis=1).max()*1000);assert dup<1e-6
 v=Q[I[selected]].reshape(-1,3);lo=v.min(0);hi=v.max(0);tests={};skip=[]
 for n,x in parts.items():
  if n=='Legs/0':continue
  if (x.points.max(0)<lo).any()or(x.points.min(0)>hi).any():skip.append(n);continue
  t=x.points[x.triangles];keep=((t.min(1)<=hi)&(t.max(1)>=lo)).all(1)
  if keep.any():tests[n]=(x,keep)
  else:skip.append(n)
 return Q,dup,tests,skip
def proper(parts):
 Q,dup,tests,skip=context(parts);r={'Legs_self_or_complement':gate.exact_batch(Q,I,selected)}
 for n,(x,keep)in tests.items():r[n]=gate.cross_batch(Q,I,x.points,x.triangles,selected_a=selected,selected_b=keep)
 return r,{'actual_context_owners':len(parts),'actual_duplicate_world_max_mm':dup,'tested_context':{n:int(k.sum())for n,(x,k)in tests.items()},'other_bbox_disjoint':skip,'actual_proper_pair_counts':{n:len(v)for n,v in r.items()}}
