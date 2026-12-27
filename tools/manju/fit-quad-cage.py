"""Fit one mirror-symmetric head cage and a shared 3D head tilt to raw views.
This is an orthographic approximation to a generated clip, not a calibrated
scan. Raw images retain their pose/roll. The fit uses only visible silhouette
edges; ears and neck are separate, and genuinely occluded boundaries are
excluded. Source pixels stay private. Outputs are numeric control points.
"""
import argparse, json, subprocess as sp, io
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('out',type=Path);p.add_argument('--max-evals',type=int,default=35);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
# These approximate yaw priors are manually identified from the visible turn.
# There is a discontinuity: the face switches sides near 3 s.
views=[
 (0,0,'front','fit'),(42,-40,'oblique right','fit'),(63,-78,'near profile right','fit'),
 (78,83,'near profile left','fit'),(138,180,'back','fit'),
 (30,-24,'quarter right','holdout'),(48,-53,'later oblique right','holdout'),(90,99,'side left','holdout')]
# All camera coordinates use the same original pixel reference. No per-frame
# scaling or re-levelling. Pose estimates include shared head pitch and roll.
top=124.;H=528.;mid=np.array([360.,388.])
levels=np.linspace(.055,.955,32)
def frame(n):
 return np.asarray(Image.open(io.BytesIO(sp.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-']))).convert('RGB')).astype(float)
def rows(arr,yaw):
 out=[];X=np.arange(arr.shape[1])
 for frac in levels:
  yy=round(top+H*frac);vals=[]
  for y in range(yy-1,yy+2):
   q=arr[y];bg=np.median(np.r_[q[:26],q[-26:]].reshape(-1,3),axis=0);xs=np.flatnonzero((np.linalg.norm(q-bg,axis=1)>25)|(q.max(axis=1)<135))
   if len(xs)>12:vals.append([xs.min(),xs.max()])
  if not vals:continue
  L,R=np.median(vals,axis=0)
  # Ear or neckline may occlude the skull itself. Retain the unobscured
  # side, rather than fitting the head to ear outlines or the neck.
  if abs(yaw)<15 or abs(yaw)>155:
   use=[frac<.60 or .865<frac<.94]*2
  elif abs(yaw)<67:
   use=[frac<.61,frac<.61] if frac<.61 else ([False,frac<.96] if yaw<0 else [frac<.96,False])
  else:
   use=[frac<.845,frac<.965] if yaw<0 else [frac<.965,frac<.845]
  for i,x in enumerate([L,R]):
   if use[i]:out.append([(x-mid[0])/H,(mid[1]-yy)/H,i])
 return np.asarray(out)
obs=[rows(frame(n),yaw) for n,yaw,_,_ in views]
# Base surface exactly parallels the stationary seed profile from R7.
rings=np.array([[0,.004,.302,.299],[.014,.037,.312,.232],[.045,.113,.325,.06],[.085,.176,.346,-.09],[.13,.231,.361,-.162],[.18,.288,.365,-.207],[.22,.298,.370,-.241],[.27,.310,.362,-.294],[.31,.319,.360,-.329],[.345,.335,.367,-.353],[.40,.350,.389,-.377],[.465,.375,.406,-.396],[.53,.398,.427,-.407],[.59,.410,.431,-.414],[.65,.408,.425,-.412],[.72,.396,.410,-.397],[.79,.369,.379,-.366],[.85,.332,.340,-.328],[.90,.283,.292,-.283],[.94,.226,.233,-.226],[.975,.145,.149,-.145],[.99,.091,.094,-.091],[1,.003,.003,-.003]])
yy=np.linspace(0,1,101);th=np.linspace(0,2*np.pi,97)
Y,T=np.meshgrid(yy,th,indexing='ij');r,f,b=[np.interp(Y,rings[:,0],rings[:,j]) for j in [1,2,3]];X=r*np.sin(T);C=(f+b)/2
def gg(x,y,a,b,s,t):return np.exp(-.5*(((x-a)/s)**2+((y-b)/t)**2))
def feature(x,y):return -.029*gg(abs(x),y,.175,.343,.080,.068)+.055*gg(x,y,0,.241,.032,.027)+.025*gg(x,y,0,.276,.031,.052)+.022*gg(x,y,0,.149,.052,.019)-.010*gg(x,y,0,.122,.048,.011)+.009*gg(x,y,0,.11,.048,.011)+.012*gg(abs(x),y,.20,.235,.085,.06)
def rawskin(x,y):
 R,F,B=[np.interp(y,rings[:,0],rings[:,j]) for j in [1,2,3]];cc=(F+B)/2
 return cc+(F-cc)*np.maximum(0,1-np.clip(abs(x)/R,0,1)**2.6)**(1/2.6)+feature(x,y)
raw=rawskin(X,Y);ax=abs(X);wx=np.exp(-((ax-.172)/.099)**4);wy=np.exp(-((Y-.36)/.083)**4)
relief=rawskin(.172,.36)-.17*(ax-.172)+.19*(Y-.36)
ZS=raw+wx*wy*.81*np.clip(relief-raw,-.028,.028)*(wx*wy>=.001)
Z=np.where(np.cos(T)>=0,ZS,C+(C-b)*np.cos(T))
# Nine vertical levels and seven azimuth controls. Catmull-Rom gives a
# fixed continuous subdivided cage; only the coarse scalar controls are fit.
N=9;M=7
def basis(t,n):
 q=np.clip(t,0,1)*(n-1);i=np.floor(q).astype(int);u=q-i;W=np.zeros((len(q),n))
 for d,v in zip([-1,0,1,2],[-.5*u+u*u-.5*u**3,1-2.5*u*u+1.5*u**3,.5*u+2*u*u-1.5*u**3,-.5*u*u+.5*u**3]):
  np.add.at(W,(np.arange(len(q)),np.clip(i+d,0,n-1)),v)
 return W
By=basis(yy,N);Bt=basis(np.arccos(np.cos(th))/np.pi,M);ct=np.cos(T)
def expand(q):
 Xc=np.zeros((N,3));Zc=np.zeros((N,M));Xc[1:-1]=q[:(N-2)*3].reshape(N-2,3);Zc[1:-1]=q[(N-2)*3:].reshape(N-2,M);return Xc,Zc
Q=(N-2)*(3+M)
def geometry(q):
 xc,zc=expand(q);sc=By@xc
 xx=X*(1+sc[:,0,None]+sc[:,1,None]*ct**2+sc[:,2,None]*ct**3);zz=Z+By@zc@Bt.T
 return xx,Y-.5,zz
def make_pose(g,roll,pitch):
 x,y,z=g;c,s=np.cos(roll),np.sin(roll);ca,sa=np.cos(pitch),np.sin(pitch)
 y,z=ca*y-sa*z,sa*y+ca*z
 return c*x-s*y,s*x+c*y,z
def envelope(g,yaw,ys):
 x,y,z=g;c,s=np.cos(yaw),np.sin(yaw);u=c*x-s*z
 # For all fixed meridians, interpolate the actual projected continuous
 # quad strip at target screen heights; projected y is monotone for the
 # fitted small common head tilt, except at collapsed poles.
 yy=np.maximum.accumulate(y,axis=0)
 vals=np.array([np.interp(ys,yy[:,j],u[:,j]) for j in range(u.shape[1])])
 return np.stack([np.min(vals,axis=0),np.max(vals,axis=0)],axis=1)
fitidx=list(range(5));holdidx=list(range(5,8));V=len(fitidx)
pri=np.deg2rad([views[i][1] for i in fitidx])
# Camera model: shared roll/pitch/scale, per-view yaw and small framing
# translations with regularization. One consistent physical head pose.
p0=np.r_[np.deg2rad(6.26),0.,1.,pri,np.zeros(2*V)]
lo=np.r_[np.deg2rad(-3),np.deg2rad(-9),.93,pri-np.deg2rad([5,16,12,12,8]),np.full(2*V,-.040)]
hi=np.r_[np.deg2rad(13),np.deg2rad(9),1.07,pri+np.deg2rad([5,16,12,12,8]),np.full(2*V,.040)]
def split(p):return p[:3],p[3:3+V],p[3+V:].reshape(V,2)
def pull(g,p,indexes):
 (roll,pitch,scale),yaws,offset=split(p);P=make_pose(g,roll,pitch)
 rr=[]
 for j,i in enumerate(indexes):
  o=obs[i];dx,dy=offset[j];pr=envelope(P,yaws[j],(o[:,1]-dy)/scale);x=pr[np.arange(len(o)),o[:,2].astype(int)]*scale+dx
  rr.append(x-o[:,0])
 return np.concatenate(rr)
def reg_pose(p):
 (r,t,s),ya,off=split(p)
 # Priors in scaled silhouette units; offsets limited to framing jitter.
 return np.r_[.48*(r-np.deg2rad(6.26)),.11*t, .28*(s-1),.080*(ya-pri),.21*off.ravel()]
def eye_axis(g,p):
 (roll,pitch,scale),ya,off=split(p)
 x,y,z=g;he=.357
 k=int(np.argmin(abs(yy-he)));front=th<=np.pi/2
 # Eye geometry remains at actual x ±.169, y=.357 and follows the sculpted skin.
 zz=float(np.interp(.169,x[k,front],z[k,front]))
 P=make_pose((np.array([-.169,.169]),np.array([he-.5,he-.5]),np.full(2,zz)),roll,pitch)
 x1,y1,z1=P;u=np.cos(ya[0])*x1-np.sin(ya[0])*z1;dx,dy=off[0]
 U=u*scale+dx;V=y1*scale+dy
 wantx=(np.array([274.4757085,457.15248227])-360)/528
 wanty=(388-np.array([485.93319838,465.88855117]))/528
 # The roll constraint is stronger than a single silhouette row; the eye
 # position constraints are weak because the source's face center disagrees.
 return np.r_[4.0*((V[1]-V[0])-(wanty[1]-wanty[0])),1.3*(U-wantx),1.3*(V-wanty)]
def reg_shape(q):
 xc,zc=expand(q)
 return np.r_[.14*xc.ravel(),.25*zc.ravel(),
 .17*np.diff(xc,n=2,axis=0).ravel(),.35*np.diff(zc,n=2,axis=0).ravel(),.40*np.diff(zc,n=2,axis=1).ravel()]
zero=np.zeros(Q)
cam=least_squares(lambda p:np.r_[pull(geometry(zero),p,fitidx),reg_pose(p),eye_axis(geometry(zero),p)],p0,bounds=(lo,hi),loss='soft_l1',f_scale=.022,max_nfev=28)
qlo=np.r_[np.tile([-.16,-.11,-.075],N-2),np.full((N-2)*M,-.065)]
qhi=-qlo
# Run the joint constrained fit. A shared pose, fixed source-frame selection
# and the same silhouette observations are used for seed and fitted shape.
def res(z):
 p=z[:len(p0)];q=z[len(p0):]
 return np.r_[pull(geometry(q),p,fitidx),reg_pose(p),eye_axis(geometry(q),p),reg_shape(q)]
fit=least_squares(res,np.r_[cam.x,zero],bounds=(np.r_[lo,qlo],np.r_[hi,qhi]),loss='soft_l1',f_scale=.022,max_nfev=a.max_evals)
fp=fit.x[:len(p0)];q=fit.x[len(p0):];xc,zc=expand(q)
def per(g,p):
 (roll,pitch,scale),ya,off=split(p);P=make_pose(g,roll,pitch);r=[]
 for j,i in enumerate(fitidx):
  o=obs[i];dx,dy=off[j];pr=envelope(P,ya[j],(o[:,1]-dy)/scale);x=pr[np.arange(len(o)),o[:,2].astype(int)]*scale+dx;rr=x-o[:,0]
  r.append(dict(frame=views[i][0],name=views[i][2],yaw_deg=float(np.rad2deg(ya[j])),mean_abs=float(abs(rr).mean()),max_abs=float(abs(rr).max()),observation_count=len(o),offset=off[j].tolist()))
 return r
def held(g,p):
 roll,pitch,scale=p[:3];P=make_pose(g,roll,pitch);ret=[]
 for i in holdidx:
  o=obs[i];prior=np.deg2rad(views[i][1])
  def fun(k):
   yaw,dx,dy=k;pr=envelope(P,yaw,(o[:,1]-dy)/scale);x=pr[np.arange(len(o)),o[:,2].astype(int)]*scale+dx
   return np.r_[x-o[:,0],.08*(yaw-prior),.21*dx,.21*dy]
  f=least_squares(fun,[prior,0,0],bounds=([prior-.21,-.04,-.04],[prior+.21,.04,.04]),max_nfev=20)
  rr=fun(f.x)[:-3];ret.append(dict(frame=views[i][0],name=views[i][2],yaw_deg=float(np.rad2deg(f.x[0])),mean_abs=float(abs(rr).mean()),max_abs=float(abs(rr).max()),offset=f.x[1:].tolist(),observation_count=len(o)))
 return ret
report={'common_pose_seed':{'roll_deg':float(np.rad2deg(cam.x[0])),'pitch_deg':float(np.rad2deg(cam.x[1])),'scale':float(cam.x[2])},'common_pose_fitted':{'roll_deg':float(np.rad2deg(fp[0])),'pitch_deg':float(np.rad2deg(fp[1])),'scale':float(fp[2])},'seed_fit':per(geometry(zero),cam.x),'cage_fit':per(geometry(q),fp),'seed_holdout':held(geometry(zero),cam.x),'cage_holdout':held(geometry(q),fp),'seed_eye_axis_residual':eye_axis(geometry(zero),cam.x).tolist(),'cage_eye_axis_residual':eye_axis(geometry(q),fp).tolist(),'control_count':Q,'nfev':fit.nfev,'termination':fit.message}
print(json.dumps(report,indent=2))
(a.out/'fit-report.json').write_text(json.dumps(report,indent=2))
(a.out/'cage.json').write_text(json.dumps({'width_controls':xc.round(8).tolist(),'depth_controls':zc.round(8).tolist()},indent=2))
