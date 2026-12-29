from pathlib import Path
import json,hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;T=D/'train';q=json.load(open(T/'packet.json'));cfg=q['camera'];S=cfg['size'];px=cfg['span_m']/S;ctr=np.array(cfg['center_m']);angles=[180,135,90,112.5];axes=np.array([[np.cos(np.deg2rad(y)),-np.sin(np.deg2rad(y))]for y in angles]);ms=[np.load(T/f'view-{y}.npz')['isolated78']for y in angles];rays=np.array([[np.cos(t),np.sin(t)]for t in np.linspace(0,2*np.pi,8,endpoint=False)])
def clip(poly,n,b):
 out=[]
 for x,y in zip(poly,np.roll(poly,-1,axis=0)):
  dx=x@n-b;dy=y@n-b
  if dx<=1e-12:out.append(x)
  if (dx<=0)!=(dy<=0):out.append(x+(y-x)*dx/(dx-dy))
 return np.array(out)
def poly(lo,hi):
 p=np.array([[-.4,-.4],[.4,-.4],[.4,.4],[-.4,.4]])
 for n,a,b in zip(axes,lo,hi):
  p=clip(p,n,b)
  if len(p)<3:return None
  p=clip(p,-n,-a)
  if len(p)<3:return None
 e=np.roll(p,-1,axis=0);z=p[:,0]*e[:,1]-p[:,1]*e[:,0];ar=z.sum()/2
 if ar<=1e-12:return None
 cen=((p+e)*z[:,None]).sum(0)/(6*ar);ns=np.vstack([axes,-axes]);bs=np.r_[hi,-lo];d=ns@rays.T;lim=np.where(d>1e-10,(bs-ns@cen)[:,None]/np.maximum(d,1e-10),np.inf)
 return cen,lim.min(0)
def lens_support(p,n):
 a,b=np.exp(p[:2]);u=np.array([np.cos(p[2]),np.sin(p[2])]);v=np.array([-u[1],u[0]]);A=abs(n@u)*a;B=abs(n@v)*b;t=np.clip(A/(2*np.maximum(B,1e-10)),0,1);return A*t+B*(1-t*t)
rr=np.flatnonzero(np.logical_and.reduce([m.any(1)for m in ms]));assert len(rr)==200 and np.all(np.diff(rr)==1)
cent=[];ac=[];bc=[];errs=[];relax=0
for y in rr:
 b=[np.flatnonzero(m[y])for m in ms];assert all(np.all(np.diff(a)==1)for a in b)
 lo=(np.array([x.min()for x in b])-S/2)*px;hi=(np.array([x.max()+1 for x in b])-S/2)*px
 z=poly(lo,hi)
 if z is None:relax+=1;z=poly(lo-.5*px,hi+.5*px)
 assert z is not None;cen,rad=z;cent.append(cen);ac.append(rad);w=(hi-lo)/2;lower=px*.5;upper=2*max(w)
 sols=[]
 for th in [0,np.pi/4,np.pi/2,3*np.pi/4]:
  p0=np.r_[np.log(np.clip([max(w),min(w)],lower*1.0001,upper*.9999)),th]
  sol=least_squares(lambda p:(lens_support(p,axes)-w)/px,p0,bounds=([np.log(lower),np.log(lower),-np.pi],[np.log(upper),np.log(upper),np.pi]),max_nfev=65,ftol=1e-8,xtol=1e-8,gtol=1e-8)
  sols.append((float(np.sqrt(np.mean(sol.fun**2))),sol.x))
 err,p=min(sols,key=lambda a:a[0]);errs.append(err);a,b=np.exp(p[:2]);n=np.array([np.cos(p[2]),np.sin(p[2])]);v=np.array([-n[1],n[0]]);A=(rays@n/a)**2;B=abs(rays@v)/b;rad=2/(B+np.sqrt(B*B+4*A));assert np.all(rad>0);bc.append(rad)
assert np.mean(errs)<=.5 and np.mean(np.array(errs)<=.75)>=.95,'four-view actual lens support rejected'
c=gaussian_filter1d(np.array(cent),1.5,axis=0,mode='nearest');a=gaussian_filter1d(np.array(ac),1.5,axis=0,mode='nearest');b=gaussian_filter1d(np.array(bc),1.5,axis=0,mode='nearest');assert min(a.min(),b.min())>0
rate=np.sqrt(1+np.sum((np.gradient(c,axis=0)/px)**2,axis=1))+.35*np.sqrt(np.mean((np.gradient(a,axis=0)/px)**2,axis=1));s=np.r_[0,np.cumsum((rate[1:]+rate[:-1])/2)];s/=s[-1];station=np.interp(np.linspace(0,1,8),s,rr)
c0=np.stack([np.interp(station,rr,c[:,j])for j in range(2)],1)+ctr[[0,2]];y0=ctr[1]-(station+.5-S/2)*px;C=np.c_[c0[:,0],y0,c0[:,1]]
rrA=np.stack([np.interp(station,rr,a[:,j])for j in range(8)],1);rrB=np.stack([np.interp(station,rr,b[:,j])for j in range(8)],1)
np.savez_compressed(T/'scaffold.npz',centers=C,A=rrA,B=rrB,rays=rays,stations=station)
receipt={'common_rows':len(rr),'half_pixel_relaxation_rows':relax,'lens_support_fit_mean_RMS_px':float(np.mean(errs)),'lens_rows_under_point75px':int(np.sum(np.array(errs)<=.75)),'min_radial_mm_A_B':[float(rrA.min()*1000),float(rrB.min()*1000)],'common_centers_and_stations':True}
(D/'scaffold-receipt.json').write_text(json.dumps(receipt,indent=2));print(receipt)
