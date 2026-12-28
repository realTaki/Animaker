import sys
sys.path.insert(0,'..')
from fit_masks_only import *
from scipy.special import logsumexp
import json,hashlib
from pathlib import Path
P2=json.load(open('protocol.json'));DS=48;PH=12
tt=np.linspace(.025,.975,43);pp=np.linspace(0,2*np.pi,PH,endpoint=False);T=np.repeat(tt,PH);Phi=np.tile(pp,len(tt))
B2=bs(T);BT2=bs(T,4);CF=np.cos(Phi);SF=.76*np.sin(Phi)+.24*np.sin(Phi)**2
def model_samples(q):
 cx=B2@q[:6];cy=B2@q[6:12];w=B2[:,:5]@q[12:17];d=B2[:,:5]@q[17:22];theta=BT2@q[22:];c=np.cos(theta);s=np.sin(theta);u=CF*w;v=SF*d
 P=np.c_[cx+c*u-s*v,cy+s*u+c*v,.5-T]
 J=np.zeros((len(T),3,26));J[:,0,:6]=B2;J[:,1,6:12]=B2
 J[:,0,12:17]=(c*CF)[:,None]*B2[:,:5];J[:,1,12:17]=(s*CF)[:,None]*B2[:,:5]
 J[:,0,17:22]=(-s*SF)[:,None]*B2[:,:5];J[:,1,17:22]=(c*SF)[:,None]*B2[:,:5]
 J[:,0,22:]=(-s*u-c*v)[:,None]*BT2;J[:,1,22:]=(c*u-s*v)[:,None]*BT2
 return P.reshape(len(tt),PH,3),J.reshape(len(tt),PH,3,26)
def row_targets(obs,rec):
 cam=np.array(rec['camera_target']);center=np.array(rec['center']);H=rec['height'];scale=rec['scale'];data=[];valid=[];dirs=[];intervals=[]
 for k in range(6):
  R=np.array(rec['fit'][k]['view_rotation_R']);r=R[0];dirs.append(np.stack([r,-r]))
  m=readm(obs/f'{k:02d}-global.png')>0;Y=np.zeros((len(tt),2));ok=np.zeros(len(tt),bool);multi=0
  for i,tval in enumerate(tt):
   z=center[2]+H*(.5-tval);j=int(round(320-scale*(z-cam[2])-.5));j=np.clip(j,1,638)
   # Robust to raster quantization: compute medians over 3 neighboring rows, do not fill true holes.
   ext=[];dis=[]
   for row in range(j-1,j+2):
    idx=np.flatnonzero(m[row])
    if len(idx)==0:continue
    x=((idx+.5-320)/scale+(cam-center)@r)/H
    ext.append([x.max(),-x.min()])
    # More than 2px of actual source mask gap is genuine disconnected row for this proxy.
    dis.append(bool(np.any(np.diff(idx)>3)))
   if ext:Y[i]=np.median(ext,axis=0);ok[i]=True;multi+=sum(dis)>len(dis)/2
  valid.append(ok);data.append(Y);intervals.append(dict(view=k,eligible_rows=int(ok.sum()),disjoint_rows=int(multi)))
 return np.array(data),np.array(valid),np.asarray(dirs),intervals
def fitrow(Y,OK,D,q0):
 Yv=Y[OK].ravel();weight=.85 # uniform data weight preserves all available observed slices
 assert len(Yv)>300;last=[None,None,None]
 def rj(q):
  if last[0] is not None and np.array_equal(q,last[0]):return last[1],last[2]
  P,J=model_samples(q)
  # 6 views ×43 slices ×2 min/max supports ×12 cross-section samples, all differentiable.
  val=np.einsum('krc,tpc->ktrp',D,P)/TEMP
  l=logsumexp(val,axis=3);w=np.exp(val-l[...,None]);h=l*TEMP
  Jh=np.einsum('ktrp,krc,tpci->ktri',w,D,J)/SIG
  Rdata=weight*(h[OK].ravel()-Yv)/SIG;Jdata=weight*Jh[OK].reshape(-1,26)
  p=.40*(q-q0)/Pscale;pj=.40*np.diag(1/Pscale)
  Tw=np.array([[1.,-2,1,0],[0,1,-2,1]]);j=np.zeros((2,26));j[:,22:]=.3*Tw
  R=np.r_[Rdata,p,.3*Tw@q[22:]];JJ=np.vstack([Jdata,pj,j]);last[:]=[q.copy(),R,JJ];return R,JJ
 rf=lambda p:rj(p)[0];jf=lambda p:rj(p)[1]
 J0=jf(q0);fd=np.zeros_like(J0)
 for i in range(26):
  e=np.zeros(26);e[i]=1e-6;fd[:,i]=(rf(q0+e)-rf(q0-e))/(2e-6)
 jd=float(np.max(abs(fd-J0)));assert jd<1e-4,jd
 n=len(Yv)
 def rho(s):
  a=np.sqrt(1+s[:n]/(1.5**2));r=np.empty((3,len(s)))
  r[0,:n]=2*(1.5**2)*(a-1);r[1,:n]=1/a;r[2,:n]=-.5/(1.5**2*a**3);r[0,n:]=s[n:];r[1,n:]=1;r[2,n:]=0;return r
 st=time.monotonic();res=least_squares(rf,q0,jac=jf,bounds=(lo,hi),loss=rho,max_nfev=80,ftol=1e-8,gtol=1e-8,xtol=1e-8)
 return res.x,dict(seconds=time.monotonic()-st,nfev=res.nfev,njev=res.njev,objective=float(res.cost),jacobian_FD_max_abs=jd,valid_scalar_observations=n)
def val(q,obs,rec):
 cam=np.array(rec['camera_target']);center=np.array(rec['center']);scale=rec['scale'];H=rec['height'];p=model(q,False)*H+center
 ious=[]
 for k in [6,7]:
  R=np.asarray(rec['fit'][k]['view_rotation_R']);z=raster(p-cam,I,R,640,scale)
  m=readm(obs/f'{k:02d}-global.png')>0;v=np.isfinite(z);ious.append(float((m&v).sum()/(m|v).sum()))
 return float(np.mean(ious)),ious
out=dict(protocol_sha=hashlib.sha256(open('protocol.json','rb').read()).hexdigest(),code_sha=hashlib.sha256(open(__file__,'rb').read()).hexdigest(),runs=[])
for k in ['side_lock_1','side_lock_2']:
 obs=Path('../observations')/k;rec=json.load(open(obs/'obs-camera.json'));q0=observed_initial(obs,rec)
 Y,ok,D,multi=row_targets(obs,rec);q,result=fitrow(Y,ok,D,q0)
 blend=[]
 for lam in [0.,.25,.5,.75,1.]:
  x=(1-lam)*q0+lam*q;score,individual=val(x,obs,rec);blend.append(dict(lam=lam,mean_val_IoU=score,view_values=individual))
 best=max(blend,key=lambda x:x['mean_val_IoU']);sel=best['lam'] if best['mean_val_IoU']>=blend[0]['mean_val_IoU']+.01 else 0.
 result.update(dict(part=k,initial=q0.tolist(),row_fit=q.tolist(),selected=((1-sel)*q0+sel*q).tolist(),lambda_selected=sel,validation_scores=blend,source_disjoint_rows=multi))
 print(k,'nfev',result['nfev'],'seconds',result['seconds'],'selected',sel,'val',[(x['lam'],round(x['mean_val_IoU'],4)) for x in blend],'multi',multi,flush=True)
 out['runs'].append(result)
Path('frozen-row-controls.json').write_text(json.dumps(out,indent=2,allow_nan=False));assert len(json.load(open('frozen-row-controls.json'))['runs'])==2
