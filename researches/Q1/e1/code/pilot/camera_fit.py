"""Source-only rigid-camera test, variable projection of true tracked 2D
semantic locations. Exact same train and angular reserves as the frozen
roster; all score-marker tracks excluded from camera objective."""
import os
from pathlib import Path
import json,csv,time,hashlib
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;S=Path(os.environ['ANIMAKER_Q1_INPUT_DIR'])
P=json.load(open(S/'bare-frame-poses.json'))['frames'];phase=np.array([r['phase']for r in P]);yaw=np.array([r['yaw']for r in P]);sel={int(r['frame']):r for r in csv.DictReader(open(S/'bare-selected.csv'))};train={i for i in sel if sel[i]['role']=='train'};held={i for i in sel if sel[i]['role']=='holdout'}
T=json.load(open(D/'actual-semantic-tracks.json'))['tracks'];origin=np.array([360.,500.])
for t in T:
 d={int(f):v for f,v in t['points'].items()};ids=np.array(sorted(set(d)&set(sel)));t['ids']=ids;t['uv']=np.array([d[i][:2]for i in ids])-origin;t['w']=np.array([1/(1+(d[i][2]/.85)**2+(d[i][3]/24)**2) for i in ids]);t['istrain']=np.isin(ids,list(train))
 assert t['istrain'].sum()>=5
camera=[t for t in T if t['role']=='camera'];score=[t for t in T if t['role']=='score']
knots=np.linspace(0,360,9);bd=np.array([3.,4.5,6.,7.,6.,4.5,3.,4.,4.])
def rots(theta,roll=0.,pitch=0.):
 # Orthographic camera fixed in source axes, tilt by two globally shared
 # Euler axes. This is one constant 3D rotation axis, not independent per-view roll.
 th=np.radians(theta);co=np.cos(th);sn=np.sin(th);z=np.zeros_like(co);u=np.ones_like(co)
 A=np.stack([co,z,-sn,z,u,z,sn,z,co],axis=-1).reshape(-1,3,3);ra,pa=np.radians([roll,pitch]);ca,sa=np.cos(ra),np.sin(ra);cb,sb=np.cos(pa),np.sin(pa)
 Q=np.array([[ca,-sa,0],[sa,ca,0],[0,0,1.]])@np.array([[1.,0,0],[0,cb,-sb],[0,sb,cb]]);return (Q[None]@A)[:,:2],Q
def model(q):
 q=np.pad(np.asarray(q,float),(0,9-len(q)));cor=CubicSpline(knots,np.r_[0.,q[:7],0.],bc_type='periodic')(phase);angle=-(phase+cor);B,Q=rots(angle,q[7],q[8]);return B,cor,Q
def landmark(t,B):
 bs=B[t['ids'][t['istrain']]];uv=t['uv'][t['istrain']];w=t['w'][t['istrain']];A=bs.reshape(-1,3);b=uv.reshape(-1);sw=np.repeat(np.sqrt(w),2)
 # Linear variable projection; robust one-step downweight on actual marker-xyz
 # residual. Same robust shape estimator applied to all models/marker groups.
 x=np.linalg.lstsq(A*sw[:,None],b*sw,rcond=None)[0];err=np.linalg.norm(bs@x-uv,axis=1);scale=np.where(err>3,3/np.maximum(err,1e-8),1.);sw=np.repeat(np.sqrt(w*scale),2);x=np.linalg.lstsq(A*sw[:,None],b*sw,rcond=None)[0]
 # Evidence of observability, not an artificial 3D ground truth.
 sv=np.linalg.svd(A*sw[:,None],compute_uv=False);return x,float(sv[0]/sv[-1])
def fit_model(n,tracks):
 groups={k:sum(t['region']==k for t in tracks)for k in {t['region']for t in tracks}};weights={t['id']:np.sqrt(5./groups[t['region']]/t['istrain'].sum())for t in tracks}
 def residual(q):
  B,cor,Q=model(q);r=[]
  for t in tracks:
   x,_=landmark(t,B);s=t['istrain'];v=(B[t['ids'][s]]@x-t['uv'][s])*np.sqrt(t['w'][s])[:,None]
   # pseudo-Huber on raw 2px residual prior to equal marker-group weighting
   v=np.sign(v)*np.sqrt(2*2.5**2*(np.sqrt(1+(v/2.5)**2)-1));r.extend(v.reshape(-1)*weights[t['id']])
  r.extend(q/bd[:n]*.35)
  d=np.r_[0.,q[:7],0.];r.extend(np.diff(d,2)/3*.25)
  return np.asarray(r)
 if n==0:return np.zeros(9),dict(success=True)
 fit=least_squares(residual,np.zeros(n),bounds=(-bd[:n],bd[:n]),max_nfev=140);return fit.x,dict(success=bool(fit.success),cost=float(fit.cost),nfev=int(fit.nfev),message=fit.message)
def all_obs(q):
 B,cor,Q=model(q);rr=[];xyz={}
 for t in T:
  x,cond=landmark(t,B);xyz[t['id']]=[x.tolist(),cond]
  fitted=B[t['ids']]@x
  for k,i in enumerate(t['ids']):
   true=t['uv'][k];pred=fitted[k];d=pred-true
   rr.append(dict(frame=int(i),marker=t['id'],className=t['region'],markerRole=t['role'],angleRole=sel[int(i)]['role'],source=(true+origin).tolist(),prediction=(pred+origin).tolist(),residual=d.tolist(),errorPx=float(np.linalg.norm(d)),weight=float(t['w'][k])))
 return B,cor,Q,xyz,rr
def metric(a):
 if len(a)==0:return None
 err=np.array([r['errorPx']for r in a]);d=np.array([r['residual']for r in a]);tracks=len(set(r['marker']for r in a));frames=len(set(r['frame']for r in a));return dict(n=len(a),tracks=tracks,frames=frames,mean=float(err.mean()),median=float(np.median(err)),p90=float(np.quantile(err,.9)),meanAbsXY=np.abs(d).mean(0).tolist(),rms=float(np.sqrt(np.mean(err**2))))
def summary(rows):
 out={}
 for at in ['train','holdout']:
  for mt in ['camera','score','all']:
   k=at+'/'+mt;r=[o for o in rows if o['angleRole']==at and (mt=='all' or o['markerRole']==mt)]
   out[k]=metric(r)
   for m in sorted({t['region']for t in T}):
    out[k+'/'+m]=metric([j for j in r if j['className']==m])
 return out
Q={};res={}
for nm,n in [('prior',0),('smoothYaw',7),('smoothYawAxis',9)]:
 q,info=fit_model(n,camera);B,cor,Mat,xyz,obs=all_obs(q);res[nm]=dict(parameters=q.tolist(),solver=info,axis=Mat[:,1].tolist(),yawDeltaByFrame=(-cor).tolist(),landmarks=xyz,actualReprojections=obs,summary=summary(obs));Q[nm]=q
 print(nm,'q',np.round(q,2),'train',res[nm]['summary']['train/camera'],'held score',res[nm]['summary']['holdout/score'],'held camera',res[nm]['summary']['holdout/camera'],flush=True)
# A known missing region should not become a fake calibrated yaw. Quantify
# semantic identifiability by refitting M2 on subset camera markers only
# (still same training angles; held scores not used to select or retune).
sensitivity=[]
for remove in ['ear','brow','nose']:
 tr=[t for t in camera if t['region']!=remove]
 q,info=fit_model(9,tr);B,cor,Mat,xyz,obs=all_obs(q);baseline=np.array(res['smoothYawAxis']['yawDeltaByFrame'])
 ss=dict(excludedAnatomy=remove,parameters=q.tolist(),axis=Mat[:,1].tolist(),yawDeltaByFrame=(-cor).tolist(),maxDeltaFromFull=float(np.max(abs(-cor-baseline))),summary=summary(obs),solver=info)
 sensitivity.append(ss);print('sensitivity',remove,'q',np.round(q,2),'max delta',ss['maxDeltaFromFull'],flush=True)
# Generative/reference inconsistency diagnostic. For each held view where
# at least two distinct physical feature regions are visible and observed,
# estimate an extra *single rigid camera* using ONLY camera marker XYZ
# learned on TRAIN. Check independent score groups. If they still disagree,
# these correspondences cannot be explained by the permissible rigid motion.
B=all_obs(Q['smoothYawAxis'])[0];ref=res['smoothYawAxis'];xyz={k:np.array(v[0])for k,v in ref['landmarks'].items()};free=[];skipped=[]
for f in sorted(held):
 cam=[o for o in ref['actualReprojections']if o['frame']==f and o['markerRole']=='camera'];ck=[o for o in ref['actualReprojections']if o['frame']==f and o['markerRole']=='score']
 regs={o['className']for o in cam}
 if len(cam)<7 or len(regs)<2:skipped.append(dict(frame=f,n=len(cam),regions=sorted(regs),reason='no independent multi-region camera support'));continue
 trP=np.array([xyz[o['marker']]for o in cam]);trI=np.array([o['source']for o in cam])-origin
 qp=Q['smoothYawAxis'];cp=CubicSpline(knots,np.r_[0.,qp[:7],0.],bc_type='periodic')(phase[f]);priorAngle=-(phase[f]+cp)
 def evaluate(x):
  # one rigid camera at a single held pose, plus image-plane translation,
  # no feature-specific transforms or independent shape. This diagnostic
  # is intentionally *not* the withheld camera test above.
  a,_=rots(np.array([priorAngle+x[0]]),qp[7]+x[1],qp[8]+x[2]);return a[0]
 def residual(x):
  A=evaluate(x);y=(trP@A.T+np.array(x[3:])-trI).reshape(-1)
  return np.r_[y,np.array(x)/[4,2,2,3,3]]
 sol=least_squares(residual,np.zeros(5),bounds=([-8,-5,-5,-8,-8],[8,5,5,8,8]),loss='soft_l1',f_scale=2.5)
 A=evaluate(sol.x);after=[]
 for o in ck:
  p=A@xyz[o['marker']]+np.array(sol.x[3:])+origin;n=dict(o);n['prediction']=p.tolist();n['residual']=(p-o['source']).tolist();n['errorPx']=float(np.linalg.norm(p-o['source']));after.append(n)
 free.append(dict(frame=f,regions=sorted(regs),extraPose=sol.x.tolist(),before=metric(ck),after=metric(after),cameraBefore=metric(cam),cameraAfter=float(np.mean(np.linalg.norm(trP@A.T+np.array(sol.x[3:])-trI,axis=1)))))
# Record actual held support counts. Near-rear angles use sparse ear texture,
# so any pose estimates here are fundamentally weak even if the objective fits.
out=dict(protocolSHA=hashlib.sha256((D/'protocol.json').read_bytes()).hexdigest(),tracksSHA=hashlib.sha256((D/'actual-semantic-tracks.json').read_bytes()).hexdigest(),train=sorted(train),held=sorted(held),selectedMarkerCount=len(T),cameraMarkerCount=len(camera),neverCameraFit=len(score),models=res,sensitivity=sensitivity,heldSingleCameraDiagnostic=free,heldCannotEstimateIndependently=skipped,units='raw 720x1280 source pixels. Estimates are not true 3D angle/roll labels. Training-only rigid source landmark triangulation, no target mesh, no per-frame shape.')
(D/'actual-calibration-receipt.json').write_text(json.dumps(out,separators=(',',':')))
print('single held camera only fit tracks',[(i['frame'],i['before']['mean'],i['after']['mean'])for i in free],'unobservable',skipped,flush=True)
# True predicted markers drawn on the exact source images; no model-generated
# picture substituted. Only the independently excluded marker trajectories.
fs=[0,42,55,89,112,138,168,182,202,210]
w,h=213,221;board=Image.new('RGB',(5*w,2*(h+31)),'#1e3042');dr=ImageDraw.Draw(board)
for j,f in enumerate(fs):
 im=Image.open(S/'frames'/f'{f:03d}.jpg').convert('RGB');draw=ImageDraw.Draw(im)
 old=[o for o in res['prior']['actualReprojections']if o['frame']==f and o['markerRole']=='score'];new={o['marker']:o for o in res['smoothYawAxis']['actualReprojections']if o['frame']==f and o['markerRole']=='score'}
 for o in old:
  a=np.array(o['source'])/2;b=np.array(o['prediction'])/2;c=np.array(new[o['marker']]['prediction'])/2
  draw.line([tuple(a),tuple(b)],fill='#fa791b',width=1);draw.line([tuple(a),tuple(c)],fill='#00ccdd',width=1);draw.ellipse([a[0]-1.5,a[1]-1.5,a[0]+1.5,a[1]+1.5],fill='#2340b5')
  draw.ellipse([b[0]-.8,b[1]-.8,b[0]+.8,b[1]+.8],fill='#ff7c22');draw.ellipse([c[0]-.8,c[1]-.8,c[0]+.8,c[1]+.8],fill='#00d6da')
 x=j%5*w;y=j//5*(h+31);st='FIT'if f in train else 'HELD ANGLE';dr.text((x+4,y+2),f'f{f:03d} {P[f]["yaw"]:+.1f} / {st}',fill='white')
 dr.text((x+4,y+15),f'{len(old)} excluded markers / blue source',fill='#adccdc');board.paste(im.crop((32,75,328,365)).resize((w,h)),(x,y+31))
board.save(D/'held-prediction-on-source.jpg',quality=94)
# Compact numerical comparison plot drawn directly from measured residuals.
board=Image.new('RGB',(1036,380),'#1b2937');dr=ImageDraw.Draw(board);dr.text((10,8),'ACTUAL SOURCE RIGID TRACKS / INDEPENDENT ANGULAR RESERVE / RAW PIXEL REPROJECTION ERROR',fill='white')
colors=['#d9b3a4','#38bce1','#93d67b'];k=0
for role in ['camera','score']:
 for region in ['all','brow','eye-ink','ear','mouth','nose']:
  vals=[res[nm]['summary']['holdout/'+role+('' if region=='all' else '/'+region)]for nm in res]
  if not all(v for v in vals):continue
  x=10+k*98;dr.text((x,32),role,fill='white');dr.text((x,47),region,fill='white');m=max(v['mean']for v in vals)
  # shared absolute axis 0..12 px; no per-group scaling.
  for t,(val,c) in enumerate(zip(vals,colors)):
   h=min(240,20*val['mean']);dr.rectangle([x+8+t*20,304-h,x+25+t*20,304],fill=c);dr.text((x+t*20,307),f'{val["mean"]:.1f}',fill='white')
  k+=1
dr.text((10,348),'prior pose',fill=colors[0]);dr.text((180,348),'smooth yaw only',fill=colors[1]);dr.text((365,348),'smooth yaw + constant tilted rotation axis',fill=colors[2])
board.save(D/'held-errors.jpg',quality=95)
