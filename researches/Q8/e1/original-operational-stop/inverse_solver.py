"""Bounded exact-plan A and ridge B. Does NOT import GLB source / q8_source / any held clock or label."""
import ctypes as ct
import json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
D=Path(__file__).resolve().parent;C=D/'inverse-input';SIZE=512
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
class Cache:
 def __init__(self):
  self.p=J(C/'pure-data.json');r=J(C/'cache-receipt.json')
  assert H(C/'pure-data.json')==r['pure_data_sha256'] and H(C/'native-decoder-73.npz')==r['decoder_cache_sha256']
  z=np.load(C/'native-decoder-73.npz');self.d={k:np.ascontiguousarray(z[k]) if z[k].ndim else z[k]for k in z.files}
  self.f=ct.CDLL(str(D/'owner_raster.so')).owner_raster;self.f.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];self.f.restype=None
  self.scale=np.asarray(self.p['feature_scale']);self.train=[r for r in self.p['rows']if r['split']=='train'];self.dev=[r for r in self.p['rows']if r['split']=='development']
  self.neutral=np.asarray(next(r['feature']for r in self.train if r['pure_clip']=='neutral'))
  assert np.array_equal(self.measure(np.zeros(4)),self.neutral)
  self.peaks=np.column_stack([(np.asarray(next(r['feature']for r in self.train if abs(r['author_coeff'][i]-1)<1e-7))-self.neutral)/self.scale for i in range(4)])
  # Actual calibrated pure data, not a held-informed coefficient initialization.
  for row in self.train:
   assert np.allclose(self.measure(np.asarray(row['author_coeff'])),row['feature'],atol=1e-12,rtol=0)
 def raster(self,c,i):
  d=self.d;q=np.ascontiguousarray(d[f'{i}Q']+np.einsum('v,vnd->nd',c,d[f'{i}B'],optimize=False),float)
  F=d[f'{i}F'];G=d[f'{i}G'];dep=np.full((SIZE,SIZE),-np.inf);hit=np.full((SIZE,SIZE),-1,np.int32);z=hit.copy()
  self.f(SIZE,q.ctypes.data,F.ctypes.data,len(F),G.ctypes.data,dep.ctypes.data,hit.ctypes.data,z.ctypes.data)
  return z
 def measure(self,c):
  d=self.d;f=[]
  for j in range(2):
   z=self.raster(c,j);area=d['head_area'][j]
   for i in range(1,13):
    y,x=np.where(z==i);f.extend([len(x)/area,np.sum((x+.5-SIZE/2)/(SIZE/2))/area,np.sum((y+.5-SIZE/2)/(SIZE/2))/area])
  q=d['mouth_Q']+np.einsum('v,vnd->nd',c,d['mouth_B'],optimize=False)
  if np.any(q[:,:2]<0)or np.any(q[:,:2]>SIZE):return None
  z=self.raster(c,2);roi=np.isin(z,[1,2,4])
  if roi[0].any()or roi[-1].any()or roi[:,0].any()or roi[:,-1].any():return None
  y,x=np.where(z==4);v=[]
  for centre in d['mouth_c']:
   a=abs(x+.5-centre)<=d['mouth_half']
   if not a.any():return None
   v.append(float(np.median(y[a]+.5)))
  f.append((.5*(v[0]+v[2])-v[1])/float(d['mouth_width']))
  return np.asarray(f)
 def normalized(self,x):return (np.asarray(x)-self.neutral)/self.scale
 def direct(self,x):
  t=time.monotonic();xw=self.normalized(x)
  init=lsq_linear(self.peaks,xw,bounds=(0,1),method='trf',lsq_solver='exact',tol=1e-10,max_iter=50).x
  visited={};calls=0
  def score(a):
   nonlocal calls
   key=tuple(np.asarray(a,dtype=float))
   if key in visited:return visited[key]
   if np.all(a==0):
    value=float(np.mean(xw*xw))  # previously qualified exact measured neutral
   else:
    assert calls<81;calls+=1;q=self.measure(a)
    value=float(np.mean((self.normalized(q)-xw)**2))if q is not None else float('inf')
   visited[key]=value;return value
  c=np.zeros(4);cost=score(c);start_cost=score(init)
  if start_cost<cost:c=init.copy();cost=start_cost
  # Two sweeps per fixed level, ascending controls, strict objective decrease only.
  for s in (.25,.125,.0625,.03125,.015625):
   for sweep in range(2):
    for i in range(4):
     options=[]
     for sign in (-1,1):
      a=c.copy();a[i]=np.clip(a[i]+sign*s,0,1);v=score(a)
      options.append((v,tuple(a),a))
     a=min(options,key=lambda z:(z[0],z[1]))
     if a[0]<cost:c=a[2];cost=a[0]
  assert calls<=81 and np.isfinite(cost)
  return c,{'inverse_s':time.monotonic()-t,'native_paired_view_calls':calls,'native_render_view_calls':3*calls,'objective':cost,'known_source_neutral_objective':float(np.mean(xw*xw))}
 def fit_ridge(self):
  t=time.monotonic();X=np.asarray([self.normalized(r['feature'])for r in self.train]);Y=np.asarray([r['author_coeff']for r in self.train]);n=len(X)
  W=np.linalg.solve(X.T@X/n+.01*np.eye(X.shape[1]),X.T@Y/n)
  return W,time.monotonic()-t
 def predict_ridge(self,x,W):
  t=time.monotonic();v=self.normalized(x)@W;c=np.clip(v,0,1);return c,{'inverse_s':time.monotonic()-t,'raw_coeff':v.tolist(),'native_paired_view_calls':0,'native_render_view_calls':0}
