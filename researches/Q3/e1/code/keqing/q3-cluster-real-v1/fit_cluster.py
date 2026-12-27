"""Training masks + their frozen backprojection observations ONLY; no source geometry IO."""
import numpy as np,json,time,sys
from pathlib import Path
from scipy.optimize import least_squares
from scipy.interpolate import BSpline
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from PIL import Image
from cluster_ribbon import *
D=Path(__file__).parent;out=D/'candidate';tm=json.loads((D/'train/cameras.json').read_text());S=tm['size'];sc=tm['scale'];A=np.asarray(tm['cameras'])[:,0][:,[0,2]]
masks=np.array([np.asarray(Image.open(D/f'train/mask-{i:02}.png'))==255 for i in range(len(A))]);masks[:,:360]=False
tr=json.loads((D/'preflight/observed-lower-dense-tracks.json').read_text());obsGrid=np.load(D/'preflight/observed-lower-dense-sections.npz');axis=obsGrid['axis'];xx,zz=np.meshgrid(axis,axis,indexing='ij');grid=np.stack([xx,zz],-1).reshape(-1,2)
# order from observed root identities; child only lower split, no hidden upstream.
spec=[(0,7,31,360,None),(3,4,15,360,None),(4,4,11,360,None),(6,4,11,360,None),(2,4,11,429,0)]
def profile_obs(track,rootRow):
 rec=next(t for t in tr['tracks']if t['id']==track);obs=[]
 for o in rec['obs']:
  if o['row']<=rootRow or not o['conf']:continue
  g=obsGrid['occupancy'][o['k']];lab,n=label(g,structure=np.ones((3,3)));lp=[]
  for j in range(1,n+1):
   ids=np.flatnonzero(lab.ravel()==j)
   if len(ids)>=4:lp.append(grid[ids])
  if not lp:continue
  p=min(lp,key=lambda q:np.linalg.norm(q.mean(0)-np.asarray(o['center'])))
  if np.linalg.norm(p.mean(0)-np.asarray(o['center']))>.003:raise ValueError('observed track component mismatch')
  q=p@A.T*sc+S/2;lo=q.min(0)-.5;hi=q.max(0)+.5
  obs.append(dict(row=o['row'],y=o['y'],center=p.mean(0),p=p,lo=lo,hi=hi))
 return sorted(obs,key=lambda q:q['row'])
def fit_one(track,K,N,rootRow,parent):
 obs=profile_obs(track,rootRow);assert len(obs)>=3
 y0=(S/2-rootRow)/sc
 tipRow=round(np.median([np.where(m)[0].max()for m in masks]))+1 if track==0 else obs[-1]['row']+2
 y1=(S/2-tipRow)/sc;assert y0>y1
 ts=np.array([(o['y']-y0)/(y1-y0)for o in obs]);C=np.array([o['center']for o in obs])
 # root extrapolated only from first two directly observed positions then fixed.
 slope=(C[1]-C[0])/(ts[1]-ts[0]);root=C[0]-ts[0]*slope
 DD=np.diff(np.eye(K),n=2,axis=0)
 def spline(t,z,lam=.008):
  return np.linalg.lstsq(np.vstack([basis(K,t),np.sqrt(lam)*DD]),np.r_[z,np.zeros(K-2)],rcond=None)[0]
 cx=spline(np.r_[0,ts],np.r_[root[0],C[:,0]]);cz=spline(np.r_[0,ts],np.r_[root[1],C[:,1]]);cx[0]=root[0];cz[0]=root[1]
 # infer initial major support / angle from image-only xz component covariance, transported frame.
 tw=np.r_[0.,ts,1.];dummy=pack(cx,cz,np.r_[np.full(K-1,.012),0.],np.zeros(K),[.35]*3,[.1]*3,1.)
 _,_,detail=geometry(dummy,K,N,y0,y1,tw,True)
 roll=[];width=[]
 for i,o in enumerate(obs,1):
  p=o['p'];q=p-p.mean(0);_,u=np.linalg.eigh(q.T@q/max(1,len(q)));major=u[:,-1]
  u3=np.array([major[0],0,major[1]]);W=detail['axisW'][i];B=detail['axisB'][i];ang=np.arctan2(u3@B,u3@W)
  ww=np.ptp(p@major)/2+.0006;roll.append(ang);width.append(np.clip(ww,.0005,.06))
 roll=np.unwrap(2*np.array(roll))/2
 w=np.clip(spline(np.r_[ts,1.],np.r_[width,0.],.006),.00025,.06);w[-1]=0;r=spline(ts,roll,.02)
 x0=pack(cx,cz,w,r,[.35]*3,[.10]*3,1.)
 lo=np.r_[np.full(2*K,-.14),np.full(K-1,.00025),r-2,np.full(3,.055),np.full(3,-.50),1.]
 hi=np.r_[np.full(2*K,.14),np.full(K-1,.06),r+2,np.full(3,.60),np.full(3,.50),3.]
 lo[0]=root[0]-1e-10;hi[0]=root[0]+1e-10;lo[K]=root[1]-1e-10;hi[K]=root[1]+1e-10;x0=np.clip(x0,lo,hi)
 # lower sampling for long path, all for short. No true per-strand mask or vertices.
 used=obs[::2] if len(obs)>35 else obs
 def data(x):
  P,F=geometry(x,K,N,y0,y1);rr=[]
  cx,cz,*_=unpack(x,K)
  for o in used:
   t=(o['y']-y0)/(y1-y0);p=np.array([BSpline(knots(K),cx,3)(t),BSpline(knots(K),cz,3)(t)])
   seg=segments(P,F,o['y'])
   if len(seg):
    q=seg@A.T*sc+S/2;d=np.r_[q.min((0,1))-o['lo'],q.max((0,1))-o['hi']];rr.extend(np.sign(d)*np.maximum(np.abs(d)-1.,0.))
   else:rr.extend(np.full(2*len(A),20.))
   rr.extend(.22*sc*(p-o['center']))
  return np.asarray(rr)
 def fun(x):
  cx,cz,w,r,h,c,p=unpack(x,K)
  return np.r_[data(x),50*(DD@cx),50*(DD@cz),80*(DD@w),1.2*(DD@r),1.5*np.diff(h),1.5*np.diff(c),2*np.diff(h,n=2),2*np.diff(c,n=2),.2*(p-1)]
 t=time.perf_counter();cpu=time.process_time();sol=least_squares(fun,x0,bounds=(lo,hi),method='trf',loss='soft_l1',f_scale=1.5,diff_step=2e-4,max_nfev=40,xtol=1e-6,ftol=1e-6,gtol=1e-6)
 print('track',track,'rows',len(obs),'tiprow',tipRow,'support RMS',np.sqrt(np.mean(data(x0)**2)),np.sqrt(np.mean(data(sol.x)**2)),'time',time.perf_counter()-t,flush=True)
 return dict(track=track,K=K,N=N,rootRow=rootRow,tipRow=tipRow,parent=parent,y0=y0,y1=y1,rootObserved=root.tolist(),params=sol.x.tolist(),observations=len(obs),fitNfev=sol.nfev,fitWall=time.perf_counter()-t,fitCPU=time.process_time()-cpu)
def meshes(records):
 return [geometry(np.asarray(r['params']),r['K'],r['N'],r['y0'],r['y1'])for r in records]
def save(name,records):
 items=meshes(records);data={}
 for i,(P,F) in enumerate(items):data[f'P{i}']=P;data[f'F{i}']=F
 np.savez_compressed(out/f'{name}.npz',**data);(out/f'{name}-controls.json').write_text(json.dumps(records,indent=1))
records=[fit_one(*s)for s in spec];save('assembled-before',records)
# Joint stage: bounded interior cage shifts and global width/roll per ribbon, root/tip center fixed.
base=[np.asarray(r['params'])for r in records];count=sum(2*(r['K']-2)+2 for r in records)
def apply(z):
 result=[];i=0
 for r,b in zip(records,base):
  K=r['K'];n=K-2;x=b.copy()
  x[1:K-1]+=z[i:i+n]*.003;i+=n;x[K+1:2*K-1]+=z[i:i+n]*.003;i+=n
  x[2*K:3*K-1]*=(1+.15*z[i]);i+=1;x[3*K-1:4*K-1]+=.25*z[i];i+=1
  result.append({**r,'params':x.tolist()})
 assert i==len(z);return result
obs=[]
for row in range(361,int(np.median([np.where(m)[0].max()for m in masks]))-1,4):
 entries=[]
 for m in masks:
  p=np.flatnonzero(np.diff(np.r_[False,m[row],False])).reshape(-1,2)
  if not len(p):break
  entries.append((p,p.mean(1),np.mean(np.c_[p[:-1,1],p[1:,0]],axis=1)))
 if len(entries)==len(A):obs.append(((S/2-(row+.5))/sc,entries))
def merged(seg):
 if not len(seg):return np.empty((0,2))
 q=np.asarray(seg)[np.argsort(np.asarray(seg)[:,0])];r=[q[0].copy()]
 for a,b in q[1:]:
  if a<=r[-1][1]+1e-8:r[-1][1]=max(r[-1][1],b)
  else:r.append(np.array([a,b]))
 return np.asarray(r)
def poly_points(seg):
 if len(seg)<2:return None
 q=np.unique(seg.reshape(-1,2),axis=0)
 if len(q)<3:return None
 try:return q[ConvexHull(q).vertices]
 except:return None
def sat(a,b):
 if a is None or b is None:return 0.
 if np.any(a.max(0)+.0007<b.min(0))or np.any(b.max(0)+.0007<a.min(0)):return 0.
 e=np.vstack([np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b]);n=e[:,::-1].copy();n[:,0]*=-1;n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
 aa=a@n.T;bb=b@n.T;sep=np.maximum(aa.min(0)-bb.max(0),bb.min(0)-aa.max(0))
 return max(0.,.0007-sep.max())*sc
pairs=[(i,j)for i in range(len(records))for j in range(i+1,len(records))]
calls=0
def losses(z,split=False):
 global calls
 calls+=1;r=apply(z);items=meshes(r);data=[];coll=[]
 for h,entries in obs:
  ss=[segments(P,F,h)for P,F in items];allseg=np.concatenate(ss,axis=0);polys=[poly_points(s)for s in ss]
  for i,j in pairs:
   if (i,j)==(0,4) and -.155<=h<=-.146:coll.append(0.)
   else:coll.append(sat(polys[i],polys[j]))
  if not len(allseg):
   for p,fg,bg in entries:data.extend([20.]*(2*len(p)+len(fg))+[0.]*len(bg))
   continue
  q=allseg@A.T*sc+S/2;lo=q.min(1);hi=q.max(1)
  for j,(p,fg,bg)in enumerate(entries):
   u=merged(np.c_[lo[:,j],hi[:,j]]);l=u[:,0];rr=u[:,1]
   # nearest corresponding transition type; robust tolerance one pixel.
   for a,b in p:
    d1=(l-a)[np.argmin(np.abs(l-a))];d2=(rr-b)[np.argmin(np.abs(rr-b))]
    data.extend([np.sign(d1)*max(abs(d1)-.75,0),np.sign(d2)*max(abs(d2)-.75,0)])
   for a in fg:data.append(1.2*max(0.,-np.max(np.minimum(a-l,rr-a))))
   for a in bg:data.append(2.5*max(0.,np.max(np.minimum(a-l,rr-a))))
 if split:return np.asarray(data),np.asarray(coll)
 return np.r_[np.asarray(data),3.5*np.asarray(coll),.4*z]
z0=np.zeros(count);data,co=losses(z0,True);print('joint before',len(data),len(co),np.sqrt(np.mean(data**2)),co.max(),flush=True)
t=time.perf_counter();cpu=time.process_time();lower=np.full(count,-1.);upper=np.full(count,1.);k=0
for r,b in zip(records,base):
 K=r['K'];k+=2*(K-2);w=b[2*K:3*K-1];lower[k]=max(lower[k],(.00025/w.min()-1)/.15);upper[k]=min(upper[k],(.06/w.max()-1)/.15);k+=2
assert k==count
sol=least_squares(losses,z0,bounds=(lower,upper),method='trf',loss='soft_l1',f_scale=1.5,max_nfev=35,diff_step=1e-4,xtol=1e-6,ftol=1e-6,gtol=1e-6)
after=apply(sol.x);save('final-joint',after);d1,c1=losses(sol.x,True)
report=dict(controls=count,observedUnionRows=len(obs),beforeMaskRMS=float(np.sqrt(np.mean(data**2))),finalMaskRMS=float(np.sqrt(np.mean(d1**2))),beforeSATmax=float(co.max()),finalSATmax=float(c1.max()),actualCalls=calls,nfev=sol.nfev,wall=time.perf_counter()-t,cpu=time.process_time()-cpu,rootSpec=spec)
(out/'fit-report.json').write_text(json.dumps(report,indent=1));print(report,flush=True)
