"""Only actual train binary masks/cameras consumed. No import/reading source geometry."""
import numpy as np,json,sys,time,hashlib
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
from scipy.interpolate import BSpline
from ribbon import K,N,M,TH,TS,KNOT,DEG,basis,transport,pack,unpack,geometry
from photometry import render,visible_points,normals
D=Path(__file__).parent;train=D/'train';out=D/'candidate';arm=sys.argv[1];assert arm in ['A0','R0','A1','R1'];rich=arm[0]=='R';useNormal=arm[1]=='1'
meta=json.loads((train/'cameras.json').read_text());S=meta['size'];sc=meta['scale'];y0=meta['rootY']
A=np.array(meta['cameras'])[:,0][:,[0,2]]
masks=np.array([np.asarray(Image.open(train/f'mask-{i:02}.png'))==255 for i in range(6)])
last=np.array([np.where(q)[0].max()for q in masks]);yt=float((S/2-(np.median(last)+1))/sc)
assert y0>yt and 0.05<y0-yt<.12
rootRow=int(np.ceil(S/2-y0*sc))
DD=np.diff(np.eye(K),n=2,axis=0)
def fit_spline(t,y,lam=1e-3):
 B=basis(np.clip(t,0,1));return np.linalg.lstsq(np.vstack([B,np.sqrt(lam)*DD]),np.r_[y,np.zeros(K-2)],rcond=None)[0]
rows=np.arange(rootRow,int(last.min())+1)
cent=[];ts=[]
for r in rows:
 c=[]
 for m in masks:
  q=np.flatnonzero(m[r])
  if not len(q):break
  c.append((q.mean()+.5-S/2)/sc)
 if len(c)==6:
  cent.append(np.linalg.lstsq(A,c,rcond=None)[0]);ts.append(((S/2-(r+.5))/sc-y0)/(yt-y0))
cent=np.array(cent);ts=np.array(ts)
cx=fit_spline(ts,cent[:,0],.006);cz=fit_spline(ts,cent[:,1],.006)
# Width/roll grid using observed envelope widths at real rows, no hidden coordinates.
t0=np.linspace(.015,.94,16)
dummy=pack(cx,cz,np.r_[np.full(K-1,.006),0.],np.zeros(K),.12,.20)
_,_,dd=geometry(dummy,y0,yt,np.r_[t0,1.],True)
W,B=dd['axisW'][:-1],dd['axisB'][:-1];angles=np.arange(36)*np.pi/36
cost=np.empty((len(t0),len(angles)));width0=np.empty_like(cost)
for i,t in enumerate(t0):
 row=int(np.clip(np.floor(S/2-(y0+(yt-y0)*t)*sc),rootRow,last.min()))
 tar=np.array([np.ptp(np.flatnonzero(m[row]))+1 if m[row].any()else 1 for m in masks])
 for j,r in enumerate(angles):
  U=np.cos(r)*W[i]+np.sin(r)*B[i];Z=-np.sin(r)*W[i]+np.cos(r)*B[i]
  p=np.cos(TH)[:,None]*U+(.20*np.sin(TH)**2+.12*np.sin(TH))[:,None]*Z
  widths=np.ptp(p[:,[0,2]]@A.T,axis=0)*sc
  w=np.clip(widths@tar/(widths@widths),.00025,.035)
  width0[i,j]=w;cost[i,j]=np.mean((w*widths-tar)**2)
dist=np.abs(angles[:,None]-angles[None,:]);dist=np.minimum(dist,np.pi-dist);trans=8*dist**2
dp=cost[0].copy();links=[]
for c in cost[1:]:
 x=dp[:,None]+trans;ix=x.argmin(0);links.append(ix);dp=c+x[ix,np.arange(len(angles))]
seq=[int(dp.argmin())]
for link in links[::-1]:seq.append(int(link[seq[-1]]))
seq=np.array(seq[::-1]);rr=np.unwrap(angles[seq]*2)/2;rw=width0[np.arange(len(t0)),seq]
roll=fit_spline(t0,rr,.02);w=np.clip(fit_spline(np.r_[t0,1.],np.r_[rw,0],.003),.00025,.035);w[-1]=0
x0=pack(cx,cz,w,roll,np.full(3,.12)if rich else .12,np.full(3,.20)if rich else .20,1.)
# actual source continuous intervals from observed runs for sampled rows.
obs=[]
for r in range(rootRow+1,int(last.min())-1,6):
 entries=[]
 for m in masks:
  p=np.flatnonzero(np.diff(np.r_[False,m[r],False])).reshape(-1,2)
  if not len(p):break
  entries.append((float(p[0,0]),float(p[-1,1]),p.mean(1),np.mean(np.c_[p[:-1,1],p[1:,0]],axis=1)))
 if len(entries)==6:obs.append(((S/2-(r+.5))/sc,entries))
def get_segments(P,F,h):
 T=P[F];Y=T[:,:,1];ix=np.where((Y.min(1)<h)&(Y.max(1)>=h))[0]
 if not len(ix):return np.empty((0,2,2))
 Y=Y[ix];t=T[ix];new=[]
 for a,b in [(0,1),(1,2),(2,0)]:
  ia=(Y[:,a]<h)&(Y[:,b]>=h)|(Y[:,b]<h)&(Y[:,a]>=h)
  ids=np.where(ia)[0];den=Y[ids,b]-Y[ids,a]
  q=t[ids,a]+((h-Y[ids,a])/den)[:,None]*(t[ids,b]-t[ids,a]);new.extend(zip(ids,q[:,[0,2]]))
 idx=np.array([k for k,p in new]);pts=np.array([p for k,p in new])
 if not len(idx):return np.empty((0,2,2))
 order=np.argsort(idx,kind='stable');count=np.bincount(idx,minlength=len(ix));good=np.where(count[idx[order]]==2)[0];pts=pts[order][good]
 return pts.reshape(-1,2,2)
def data_loss(x):
 P,F=geometry(x,y0,yt);res=[]
 for h,entries in obs:
  seg=get_segments(P,F,h)
  if not len(seg):
   for l,r,fg,bg in entries:res.extend([25.,25.]+[25.]*len(fg)+[0.]*len(bg))
   continue
  proj=seg@A.T*sc+S/2;lo=proj.min(1);hi=proj.max(1)
  for j,(l,r,fg,bg) in enumerate(entries):
   def tol(d):return np.sign(d)*max(abs(d)-.5,0)
   res.extend([tol(lo[:,j].min()-l),tol(hi[:,j].max()-r)])
   for p in fg:res.append(1.3*max(0,-np.max(np.minimum(p-lo[:,j],hi[:,j]-p))))
   for p in bg:res.append(2.0*max(0,np.max(np.minimum(p-lo[:,j],hi[:,j]-p))))
 return np.asarray(res)
# B's derived cues only. A never opens lights or recovered cue file.
if useNormal:
 assert json.loads((out/'cue-report.json').read_text())['passed']
 im=np.load(out/'image-cues.npz');cues=[(im[f'xy{i}'],im[f'n{i}'])for i in range(6)];cams=np.array(meta['cameras'])
 scale_normal=5*np.sqrt(len(data_loss(x0))/(3*sum(len(q)for q,n in cues)))
else:
 cues=None;scale_normal=0.
def normal_loss(x):
 P,F=geometry(x,y0,yt);vn=normals(P,F);res=[]
 for cam,(xy,target) in zip(cams,cues):
  seen,n=visible_points(P,F,cam,xy,vn);d=n-target;d[~seen]=[1.5,1.5,1.5];res.append(d.ravel())
 return np.concatenate(res)
calls=0
def fun(x):
 global calls
 calls+=1
 c,z,w,r,h,k,p=unpack(x)
 base=np.r_[data_loss(x),50*(DD@c),50*(DD@z),80*(DD@w),1.2*(DD@r)]
 if rich:base=np.r_[base,1.5*np.diff(h),1.5*np.diff(k),2*np.diff(h,n=2),2*np.diff(k,n=2),.2*(p-1.)]
 if useNormal:return np.r_[base,scale_normal*normal_loss(x)]
 return base
lo0=np.r_[np.full(2*K,-.14),np.full(K-1,.00025),roll-2.0];hi0=np.r_[np.full(2*K,.14),np.full(K-1,.035),roll+2.0]
lo=np.r_[lo0,np.full(3,.055),np.full(3,-.50),1.]if rich else np.r_[lo0,.055,-.50]
hi=np.r_[hi0,np.full(3,.60),np.full(3,.50),3.]if rich else np.r_[hi0,.60,.50]
x0=np.clip(x0,lo,hi)
start=time.perf_counter();cpu=time.process_time();print('initial',np.sqrt(np.mean(data_loss(x0)**2)), 'rows',len(obs),'parameters',len(x0),flush=True)
sol=least_squares(fun,x0,bounds=(lo,hi),method='trf',loss='soft_l1',f_scale=1.5,max_nfev=65,xtol=1e-6,ftol=1e-6,gtol=1e-6,diff_step=2e-4)
print('final',sol.nfev,sol.status,np.sqrt(np.mean(data_loss(sol.x)**2)),flush=True)
for n,x in [('initial',x0),('final',sol.x)]:
 P,F=geometry(x,y0,yt);np.savez_compressed(out/f'{arm}-{n}.npz',V=P,F=F)
 cx,cz,w,r,h,k,p=unpack(x)
 (out/f'{arm}-{n}-controls.json').write_text(json.dumps(dict(centerX=cx.tolist(),centerZ=cz.tolist(),width=w.tolist(),roll=r.tolist(),thickness=h.tolist(),camber=k.tolist(),ridge=float(p),startY=y0,tipY=yt,editable='clamped cubic path/width/roll, transported section, one apex',stations=N,section=M),indent=1))
# train-only raster IoU, import raster utilities but never call its source reader.

iou={}
for n,x in [('initial',x0),('final',sol.x)]:
 P,F=geometry(x,y0,yt);iou[n]=[]
 for a,m in zip(meta['angles'],masks):
  q,_,_=render(P,F,np.asarray(meta['cameras'][len(iou[n])]));iou[n].append(float((q&m).sum()/(q|m).sum()))
(out/f'{arm}-fit-report.json').write_text(json.dumps(dict(initialRMSpixels=float(np.sqrt(np.mean(data_loss(x0)**2))),finalRMSpixels=float(np.sqrt(np.mean(data_loss(sol.x)**2))),trainMaskIoU=iou,iterations=sol.nfev,status=sol.status,message=sol.message,observedRows=len(obs),numParameters=len(x0),wallSec=time.perf_counter()-start,cpuSec=time.process_time()-cpu,tipRowEvidence=last.tolist(),V=len(P),T=len(F),actualFunctionCalls=calls,normalScale=scale_normal,arm=arm),indent=1))
