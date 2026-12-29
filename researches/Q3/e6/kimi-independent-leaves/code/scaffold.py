"""Actual three-view observed support strips -> independent closed per-leaf editable octagonal rings."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
D=Path(__file__).resolve().parent;T=D/'train';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();q=json.load(open(T/'packet.json'));cfg=q['camera'];S=cfg['size'];px=cfg['span_m']/S;ctr=np.array(cfg['center_m']);ids=q['ids'];angles=[180,135,90];axes=np.array([[np.cos(np.deg2rad(y)),-np.sin(np.deg2rad(y))]for y in angles]);v=[np.load(T/f'view-{yo}.npz')for yo in angles];rays=np.array([[np.cos(t),np.sin(t)]for t in np.linspace(0,2*np.pi,8,endpoint=False)])
assert all(sha(T/p)==h for p,h in q['observation_file_sha256'].items())
def clip(poly,n,b):
 out=[]
 for x,y in zip(poly,np.roll(poly,-1,axis=0)):
  dx=x@n-b;dy=y@n-b
  if dx<=1e-12:out.append(x)
  if (dx<=0)!=(dy<=0):out.append(x+(y-x)*dx/(dx-dy))
 return np.array(out)
def section(lo,hi):
 P=np.array([[-.4,-.4],[.4,-.4],[.4,.4],[-.4,.4]])
 for n,a,b in zip(axes,lo,hi):
  P=clip(P,n,b)
  if len(P)<3:return None
  P=clip(P,-n,-a)
  if len(P)<3:return None
 E=np.roll(P,-1,axis=0);cross=P[:,0]*E[:,1]-P[:,1]*E[:,0];ar=cross.sum()/2
 if ar<=1e-12:return None
 cen=((P+E)*cross[:,None]).sum(0)/(6*ar);ns=np.vstack([axes,-axes]);bs=np.r_[hi,-lo];d=ns@rays.T;lim=np.where(d>1e-10,(bs-ns@cen)[:,None]/np.maximum(d,1e-10),np.inf);rr=lim.min(0)
 if min(rr)<=0:return None
 return cen,rr
raw={};res={}
for i in ids:
 masks=[x[f'isolated{i}']for x in v];rr=np.flatnonzero(np.logical_and.reduce([m.any(1)for m in masks]));assert np.all(np.diff(rr)==1) and len(rr)>150
 xy=[];radii=[];invalid=0;relax=0
 for y in rr:
  b=[np.flatnonzero(m[y])for m in masks];lo=(np.array([x.min()for x in b])-S/2)*px;hi=(np.array([x.max()+1 for x in b])-S/2)*px
  z=section(lo,hi)
  if z is None:z=section(lo-.5*px,hi+.5*px);relax+=1
  if z is None:invalid+=1;xy.append([np.nan]*2);radii.append([np.nan]*8)
  else:xy.append(z[0]);radii.append(z[1])
 assert invalid==0
 c=np.array(xy);w=np.array(radii);c=gaussian_filter1d(c,1.5,axis=0,mode='nearest');w=gaussian_filter1d(w,1.5,axis=0,mode='nearest');assert np.all(w>0)
 # shape-sensitive stations from actual centerline slope and actual width variation, no native mesh data.
 rate=np.sqrt(1+np.sum((np.gradient(c,axis=0)/px)**2,axis=1))+0.35*np.sqrt(np.mean((np.gradient(w,axis=0)/px)**2,axis=1));s=np.r_[0,np.cumsum((rate[1:]+rate[:-1])/2)];s/=s[-1];station=np.interp(np.linspace(0,1,8),s,rr);c0=np.stack([np.interp(station,rr,c[:,j])for j in range(2)],1)+ctr[[0,2]];w0=np.stack([np.interp(station,rr,w[:,j])for j in range(8)],1)
 y0=ctr[1]-(station+.5-S/2)*px
 raw[f'centers{i}']=np.c_[c0[:,0],y0,c0[:,1]];raw[f'radii{i}']=w0;raw[f'stations{i}']=station
 res[i]={'common_actual_rows':len(rr),'rows_needing_halfpixel_support_relaxation':relax,'invalid_rows':invalid,'positive_ring_radii':True,'ring_count':8,'section_vertices':8,'source_pixel_mm':px*1000}
raw['rays']=rays;np.savez_compressed(T/'scaffold.npz',**raw);(D/'scaffold-receipt.json').write_text(json.dumps(res,indent=2));print(res)
