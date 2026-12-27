"""Fit familiar fixed object-space crown envelope to calibrated raw source rows.
The input is a real existing indexed hair audit plus the same camera/source
receipt used by the renderer. Only designated fit frames drive the fit.
Held rows are evaluated independently. This is a projected physical edge
proxy, not a renderer, contact test or guarantee of strand identity.
"""
import argparse,json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
p=argparse.ArgumentParser(description=__doc__);p.add_argument('calibration',type=Path);p.add_argument('prior_audit',type=Path);p.add_argument('prior_render',type=Path);p.add_argument('out',type=Path);p.add_argument('--fit',action='store_true',help='Perform a new fit; otherwise report the frozen measured R75 proposal');a=p.parse_args()
C=json.load(open(a.calibration));D=json.load(open(a.prior_audit/'mesh-audit-input.json'));size=520;span=1.65;V=[];E=[];W=[];off=0
smooth=lambda q:np.clip(q,0,1)**2*(3-2*np.clip(q,0,1))
for i,(v,f) in enumerate(zip(D['P'],D['F'])):
 v=np.asarray(v,float);f=np.asarray(f,int);e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);e=e[np.max(v[e][:,:,1],axis=1)>.60];E.append(e+off);V.append(v);off+=len(v)
 if i==0:w=np.zeros(len(v))
 else:
  assert (len(v)-2)%12==0;w=smooth(np.floor(np.arange(len(v))/12)/5);w[-2]=0;w[-1]=1
 W.append(w)
X=np.concatenate(V);J=np.concatenate(E);w=np.concatenate(W);x,y,z=X.T;w*=smooth((y-.68)/.17)*smooth((1.115-y)/.06)*smooth((np.hypot(x,z+.025)-.10)/.12)
roll,pitch=np.deg2rad([C['common_pose']['roll_deg'],C['common_pose']['pitch_deg']]);c,s=np.cos(roll),np.sin(roll);Rz=np.array([[c,-s,0],[s,c,0],[0,0,1]]);c,s=np.cos(pitch),np.sin(pitch);Rx=np.array([[1,0,0],[0,c,-s],[0,s,c]]);R=Rz@Rx
obs=[]
for q in C['fit']+C['holdout']:
 n=q['frame'];pixel=np.asarray(Image.open(a.prior_render/f'raw-{n}.png').convert('RGB')).astype(int);r,g,b=pixel.transpose(2,0,1);mask=(pixel.max(2)<155)&(pixel.min(2)>18)&(r-g<36)&(b-g>-17);Y=[];T=[]
 for yy in range(105,181,5):
  t=np.flatnonzero(mask[yy]);
  if t.size:Y.append(yy);T.append([t.min(),t.max()])
 if len(Y)<12:raise ValueError(f'Insufficient source crown observations at frame {n}')
 obs.append((q,np.array(Y),np.array(T)))
def vertices(k):
 sx,sz,dx,dz,dy=k;d=np.c_[sx*x+dx,np.full(len(X),dy),sz*(z+.025)+dz];return X+w[:,None]*d
def residual(k,split,full=False):
 P=(vertices(k)-[0,.5,0])@R.T*C['common_pose']['scale'];res=[];details=[]
 for q,ys,target in obs:
  if q['split']!=split:continue
  theta=np.deg2rad(q['yaw_deg']);xx=(P@np.array([np.cos(theta),0,-np.sin(theta)])+q['offset'][0])*size/span+size/2;yy=size/2-(P[:,1]+q['offset'][1])*size/span;X0,X1=xx[J[:,0]],xx[J[:,1]];Y0,Y1=yy[J[:,0]],yy[J[:,1]];rows=[]
  for i,yt in enumerate(ys):
   m=(np.minimum(Y0,Y1)<=yt)&(np.maximum(Y0,Y1)>=yt)&(abs(Y1-Y0)>1e-12)
   if not m.any():raise ValueError('Physical envelope no intersection at registered row')
   xg=X0[m]+(yt-Y0[m])*(X1[m]-X0[m])/(Y1[m]-Y0[m]);rows.append([xg.min(),xg.max()])
  e=np.array(rows)-target;res.extend(e.reshape(-1));details.append(dict(frame=q['frame'],physical_mean_error_pixels=float(np.mean(abs(e))),rows=len(ys)))
 return details if full else np.asarray(res)
frozen=np.array([.05900418529525539,-.02199105021648921,.035773826393425544,.004012919676005263,.025564740948643305]);chosen=frozen
if a.fit:chosen=least_squares(lambda k:residual(k,'fit'),np.zeros(5),bounds=([-.15,-.15,-.08,-.08,-.05],[.15,.15,.08,.08,.08]),loss='soft_l1',f_scale=6,max_nfev=60).x
out={'scope':'fixed closed scalp and first-five ribbon ring fade on actual indexed physical vertices. No camera-used runtime deformation. Contact-aware accepted version adds separate true head-contact anchor masks; this is initial crown envelope proposal only','params':chosen.tolist(),'fit_used':bool(a.fit),'physical_vertices':len(X),'tested_upper_edges':len(J),'statistics':{}}
for split in ['fit','holdout']:
 b=residual(np.zeros(5),split);n=residual(chosen,split);out['statistics'][split]={'old_mae_px':float(np.mean(abs(b))),'candidate_mae_px':float(np.mean(abs(n))),'rows':len(b)//2,'old':residual(np.zeros(5),split,True),'candidate':residual(chosen,split,True)}
a.out.write_text(json.dumps(out,indent=2));print(out['params'],[(k,v['old_mae_px'],v['candidate_mae_px'])for k,v in out['statistics'].items()])
