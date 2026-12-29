"""Prospective generic joint block polling on exact original source forward.
No source labels/clip/time/true geometry read. Same original objective/init."""
import time
import numpy as np
from scipy.optimize import lsq_linear
from inverse_solver import Cache
def direct_block(cache,x):
 t=time.monotonic();xw=cache.normalized(x)
 init=lsq_linear(cache.peaks,xw,bounds=(0,1),method='trf',lsq_solver='exact',tol=1e-10,max_iter=50).x
 visited={};calls=0
 def score(a):
  nonlocal calls
  key=tuple(np.asarray(a,dtype=float))
  if key in visited:return visited[key]
  if np.all(a==0):value=float(np.mean(xw*xw))
  else:
   assert calls<81;calls+=1;q=cache.measure(a)
   value=float(np.mean((cache.normalized(q)-xw)**2))if q is not None else float('inf')
  visited[key]=value;return value
 c=np.zeros(4);cost=score(c);start_cost=score(init)
 if start_cost<cost:c=init.copy();cost=start_cost
 axes=np.eye(4)
 directions=[(axes[i]+s*axes[j])/np.sqrt(2.)for i in range(4)for j in range(i+1,4)for s in (1.,-1.)]
 assert len(directions)==12
 def poll(c,cost,dirs,s):
  options=[]
  for d in dirs:
   for sign in (-1,1):
    a=np.clip(c+sign*s*d,0,1);v=score(a);options.append((v,tuple(a),a))
  a=min(options,key=lambda z:(z[0],z[1]))
  return (a[2],a[0])if a[0]<cost else (c,cost)
 for k,s in enumerate((.25,.125,.0625,.03125,.015625)):
  c,cost=poll(c,cost,axes,s)
  c,cost=poll(c,cost,[directions[(4*k+r)%12]for r in range(4)],s)
 assert calls<=81 and np.isfinite(cost)
 return c,{'inverse_s':time.monotonic()-t,'native_paired_view_calls':calls,'native_render_view_calls':3*calls,'objective':cost,'known_source_neutral_objective':float(np.mean(xw*xw))}
