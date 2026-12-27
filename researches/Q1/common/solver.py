"""Role-neutral upright orthographic feature/outline calibration operator.
Input has only observed source tracks, silhouettes, nominal angles and frozen
role labels. No actual truth model/poses imported by this module."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
def camera(nominal,q):
 correction=CubicSpline(np.linspace(0,360,9),np.r_[0.,q,0.],bc_type='periodic')(nominal);a=np.radians(nominal+correction);c,s=np.cos(a),np.sin(a);z=np.zeros_like(a);o=np.ones_like(a)
 mat=np.stack([c,z,-s,z,o,z],-1).reshape(-1,2,3)
 return mat,correction
def prep(records,roster,center):
 # No validation/test marker coordinates enter this function.
 train={r['frame'] for r in roster if r['split']=='train'};nom=np.array([r['nominal']for r in roster]);data={}
 for r in records:
  if r['frame'] not in train:continue
  d=data.setdefault(r['id'],dict(id=r['id'],region=r['region'],role=r['role'],frames=[],xy=[]));d['frames'].append(r['frame']);d['xy'].append(r['xy'])
 ts=[]
 for t in data.values():
  ix=np.array(t['frames']);uv=np.array(t['xy'])-center;ph=nom[ix]
  if len(ix)<5 or np.ptp(ph)<35:continue
  t['frames']=ix;t['xy']=uv
  ts.append(t)
 return ts
def point(t,B):
 A=B[t['frames']].reshape(-1,3);y=t['xy'].reshape(-1);x=np.linalg.lstsq(A,y,rcond=None)[0];e=np.linalg.norm(A.reshape(-1,2,3)@x-t['xy'],axis=1);w=np.repeat(np.sqrt(np.minimum(1,2.5/np.maximum(e,1e-8))),2);x=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0];c=np.linalg.cond(A*w[:,None]);return x,float(c)
def fit(records,roster,center):
 tr=prep(records,roster,center);nom=np.array([r['nominal']for r in roster]);ct=[r for r in tr if r['role']=='camera'];region={g:sum(t['region']==g for t in ct)for g in {t['region']for t in ct}}
 assert len(region)>=3
 weights={t['id']:np.sqrt(5/region[t['region']]/len(t['frames']))for t in ct}
 def res(q):
  B,_=camera(nom,q);aa=[]
  for t in ct:
   x,_=point(t,B);r=B[t['frames']]@x-t['xy'];rr=np.sign(r)*np.sqrt(2*2**2*(np.sqrt(1+(r/2)**2)-1));aa.extend(rr.ravel()*weights[t['id']])
  aa.extend(q/8*.12);aa.extend(np.diff(np.r_[0.,q,0.],2)/4*.15)
  return np.asarray(aa)
 s=least_squares(res,np.zeros(7),bounds=(-8,8),max_nfev=140)
 q=s.x;B,c=camera(nom,q);assert np.all(np.diff(nom+c)>0)
 return dict(parameters=q.tolist(),success=bool(s.success),nfev=s.nfev,cost=float(s.cost),trainMarkerCount=len(tr),cameraMarkerCount=len(ct),regionCameraCounts=region)
def reconstruct(records,roster,center,q):
 tr=prep(records,roster,center);B,c=camera(np.array([r['nominal']for r in roster]),np.asarray(q));ret={}
 for t in tr:
  x,cond=point(t,B);ret[t['id']]=dict(xyz=x.tolist(),condition=cond)
 return ret
def marker_score(records,roster,center,q,xyz,split):
 allowed={r['frame']for r in roster if r['split']==split};B,c=camera(np.array([r['nominal']for r in roster]),np.asarray(q));rows=[];unobs=0
 for r in records:
  if r['frame']not in allowed:continue
  if r['id']not in xyz:unobs+=1;continue
  pred=B[r['frame']]@xyz[r['id']]['xyz']+center;e=float(np.linalg.norm(pred-r['xy']));rows.append(dict(**r,pred=pred.tolist(),error=e))
 def summary(x):
  if not x:return None
  d=np.array([r['error']for r in x]);return dict(n=len(x),markers=len(set(r['id']for r in x)),mean=float(d.mean()),median=float(np.median(d)),p90=float(np.quantile(d,.9)))
 out={'rows':rows,'unobservedModelMarkerCount':unobs}
 for role in ['camera','check']:
  rr=[r for r in rows if r['role']==role];out[role]=summary(rr);out[role+'Regions']={str(g):summary([r for r in rr if r['region']==g])for g in range(4)}
 return out
# Exact intersection of training observed silhouette halfplanes in each
# horizontal row. Convex support only, not inferred concave source geometry.
def clip(poly,n,bound):
 if not len(poly):return poly
 q=poly@n-bound;ret=[]
 for i,a in enumerate(poly):
  j=(i+1)%len(poly);b=poly[j];x=q[i];y=q[j]
  if x<=0:ret.append(a)
  if (x<=0)!=(y<=0):ret.append(a+(b-a)*(x/(x-y)))
 return np.asarray(ret)
def row_bounds(masks,selected,center):
 return {i:[None if not len(z:=np.flatnonzero(row)) else [z[0]-center[0],z[-1]-center[0]]for row in masks[i]]for i in selected}
def outline_score(masks,roster,center,q,split):
 train={r['frame']for r in roster if r['split']=='train'};test={r['frame']for r in roster if r['split']==split};rows=row_bounds(masks,train|test,center);B,d=camera(np.array([r['nominal']for r in roster]),np.asarray(q));D=B[:,0][:,[0,2]];H=masks.shape[1];hulls={};empty=[]
 for y in range(0,H,2):
  if sum(rows[i][y]is not None for i in train)<len(train)*.9:continue
  p=np.array([[-300,-300],[300,-300],[300,300],[-300,300]],float)
  for f in sorted(train):
   q=rows[f][y]
   if q is None:continue
   lo,hi=q;p=clip(p,-D[f],-lo);p=clip(p,D[f],hi)
  if len(p)>=3:hulls[y]=p
  else:empty.append(y)
 result=[];prediction=[]
 for f in sorted(test):
  for y,p in hulls.items():
   q=rows[f][y]
   if q is None:continue
   a=p@D[f];pp=[float(a.min()),float(a.max())];e=np.abs(np.array(pp)-q)
   result.append([f,y,*e.tolist()]);prediction.append([f,y,*pp,*q])
 out={}
 for label,lo,hi in [('all',0,H),('upper',0,200),('middle',200,280),('lower',280,H)]:
  r=np.asarray([x[2:]for x in result if lo<=x[1]<hi]);out[label]=dict(mean=float(r.mean()),median=float(np.median(r)),p90=float(np.quantile(r,.9)),n=int(r.size))if r.size else None
 return dict(metrics=out,emptyRows=empty,rows=prediction)
