"""Pilot source-only approximate camera/terminal qualification, independent of all native mesh.
Adapts same source-observation procedure as prior Willow study, with missing-front marks
initialized from actual visible rows. No generated/model landmark points."""
from pathlib import Path
import sys,json,time,hashlib,math
import numpy as np
from scipy.optimize import least_squares,linprog
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R))
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import triangulate_track,projection_jacobian
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
d=json.loads((D/'observations.json').read_text());fs=d['roster'];n=len(fs)
obs={int(k):{a:None if b is None else np.asarray(b,float)for a,b in value.items()}for k,value in d['points'].items()}
keys=[k for k,v in d['labels'].items()if v['kind']=='camera_fit'];targets=[k for k,v in d['labels'].items()if v['kind']=='target']
sp=d['camera_assumptions'];a0=np.asarray(sp['yaw_initial_abs']);alo=np.asarray(sp['yaw_lower_abs'],float)[1:];ahi=np.asarray(sp['yaw_upper_abs'],float)[1:];sl,sh=sp['scale_bounds']
g=sp['physical_gauge'];bare_mpp=g['conditional_H_m']/(g['bare_front_chin_y']-g['bare_front_crown_y'])
interocular=(g['bare_front_pupils_x'][1]-g['bare_front_pupils_x'][0])*bare_mpp
mpp=interocular/(obs[0]['far_pupil'][0]-obs[0]['near_pupil'][0])
pupil=np.array([-interocular/2,g['conditional_crown_world_y_m']-(g['bare_front_pupil_y']-g['bare_front_crown_y'])*bare_mpp,g['approx_eye_z_world_m']])
def fit(labels,variant=0):
 rows=[(i,k,obs[f][k]-obs[f]['near_pupil'],np.hypot(d['labels'][k]['sigma_px'],d['labels']['near_pupil']['sigma_px']))for i,f in enumerate(fs)for k in labels if obs[f][k]is not None]
 starts=np.clip(a0[1:]*(1+variant*.1),alo+1e-4,ahi-1e-4)
 ini=[]
 for k in labels:
  vv=[i for i,f in enumerate(fs)if obs[f][k]is not None];assert len(vv)>=2
  th=np.radians(a0[vv]);mat=np.c_[np.cos(th),np.sin(th)]
  delta=np.array([obs[fs[i]][k]-obs[fs[i]]['near_pupil']for i in vv]);xz=np.linalg.lstsq(mat,delta[:,0],rcond=None)[0]
  ini.extend([xz[0],-np.median(delta[:,1]),xz[1]])
 x=np.r_[starts,np.zeros(n-1),ini];lo=np.r_[alo,np.full(n-1,np.log(sl)),np.full(len(labels)*3,-np.inf)];hi=np.r_[ahi,np.full(n-1,np.log(sh)),np.full(len(labels)*3,np.inf)]
 ids={k:i for i,k in enumerate(labels)}
 def evaluate(v,weighted=True):
  ang=np.r_[0,v[:n-1]];sc=np.exp(np.r_[0,v[n-1:2*(n-1)]]);p=v[2*(n-1):].reshape(-1,3)
  out=[]
  for i,k,t,sig in rows:
   co,si=np.cos(np.radians(ang[i])),np.sin(np.radians(ang[i]));z=p[ids[k]];e=sc[i]*np.array([co*z[0]+si*z[2],-z[1]])-t
   out.extend(e/sig if weighted else e)
  return np.asarray(out)
 t=time.monotonic();sol=least_squares(evaluate,x,bounds=(lo,hi),x_scale='jac',max_nfev=160,loss='soft_l1',f_scale=2)
 ang=np.r_[0,sol.x[:n-1]];sc=np.exp(np.r_[0,sol.x[n-1:2*(n-1)]]);rr=evaluate(sol.x,False).reshape(-1,2);err=np.linalg.norm(rr,axis=1)
 # Numerical data Jacobian, radians, log scale, and front pixels, unweighted.
 deriv=[]
 for j in range(len(x)):
  h=1e-4;p=sol.x.copy();q=p.copy();p[j]+=h;q[j]-=h
  v=(evaluate(p,False)-evaluate(q,False))/(2*h)
  if j<n-1:v*=180/np.pi
  deriv.append(v)
 JJ=np.array(deriv).T;singular=np.linalg.svd(JJ,compute_uv=False)
 out={'labels':labels,'variant':variant,'yaw_deg':(-ang).tolist(),'relative_scale':sc.tolist(),'rms_px':float(np.sqrt(np.mean(err**2))),'max_px':float(err.max()),'monotone':bool(np.all(np.diff(ang)>0)),'dataRank':int(np.linalg.matrix_rank(JJ)),'parameters':len(x),'namedUnitCondition':float(singular[0]/singular[-1]),'success':bool(sol.success),'nfev':int(sol.nfev),'runtimeSec':time.monotonic()-t,'boundHits':{'yaw':[fs[i+1]for i,v in enumerate(ang[1:])if min(v-alo[i],ahi[i]-v)<.001],'scale':[fs[i]for i,v in enumerate(sc)if min(v-sl,sh-v)<1e-5]},'rows':[{'frame':fs[i],'name':k,'residual':r.tolist(),'normPx':float(e)}for (i,k,_,_),r,e in zip(rows,rr,err)],'shapeRelativeFrontPixels':{k:sol.x[2*(n-1):].reshape(-1,3)[i].tolist()for i,k in enumerate(labels)}}
 out['cameraGate']=bool(out['success'] and out['monotone'] and out['rms_px']<=4 and out['max_px']<=8 and out['dataRank']==out['parameters'] and not out['boundHits']['yaw'] and not out['boundHits']['scale'])
 return out
def cameras(q,scale=mpp,origin=pupil):
 out={}
 for f,yaw,s in zip(fs,q['yaw_deg'],q['relative_scale']):
  ppm=s/scale;C=Camera(origin,1280/ppm,yaw=yaw,size=(1280,720));px,py=obs[f]['near_pupil'];C.target=origin-C.axes[0]*(px-360)/ppm+C.axes[1]*(py-640)/ppm
  assert np.max(abs(projection_jacobian(C,origin)[0]-obs[f]['near_pupil']))<1e-7
  out[f]=C
 return out
def project(k,C,x):
 return [{'frame':f,'observed':obs[f][k].tolist(),'projected':projection_jacobian(C[f],np.array(x))[0].tolist(),'errorPx':float(np.linalg.norm(projection_jacobian(C[f],np.array(x))[0]-obs[f][k]))}for f in fs if obs[f][k]is not None]
def tri(k,C,train,minviews=3):
 rows=[{'view_id':str(f),'camera':C[f],'visibility':'visible'if f in train and obs[f][k]is not None else'unknown','xy':obs[f][k],'sigma_px':np.hypot(d['labels'][k]['sigma_px'],d['labels']['near_pupil']['sigma_px'])}for f in fs]
 return triangulate_track(rows,min_angle_deg=20,max_condition=20,max_rms_px=5,max_error_px=8,min_views=minviews)
def interval(k,C,train,tol=8):
 A=[];b=[]
 for f in train:
  if obs[f][k] is None:continue
  px,J,_=projection_jacobian(C[f],np.zeros(3));v=obs[f][k]-px;A.extend(J);A.extend(-J);b.extend(v+tol);b.extend(-v+tol)
 box=[]
 for j in range(3):
  v=np.eye(3)[j];a=linprog(v,A_ub=A,b_ub=b,bounds=[(None,None)]*3,method='highs');c=linprog(-v,A_ub=A,b_ub=b,bounds=[(None,None)]*3,method='highs')
  if not a.success or not c.success:return {'status':'infeasible/unbounded','boxM':None}
  box.append([float(a.fun),float(-c.fun)])
 return {'status':'feasible','pixelRectangleTolerance':tol,'boxM':box}
train=[f for f in fs if f not in [45,75]];held=[45,75]
def eval_target(k,C):
 t=tri(k,C,train)
 # triangulate_track may retain diagnostic XYZ even when rejected; derive observed readback if present without relabel.
 x=t.get('xyz');repro=project(k,C,x)if x is not None else []
 h=[q['errorPx']for q in repro if q['frame']in held]
 return {'triangulation':t,'reprojection':repro,'heldPx':h,'heldGate':bool(len(h)==2 and max(h)<=8),'conditionedBox':interval(k,C,train)}
def independent_ear(C):
 k='near_concha_branch_junction';r=tri(k,C,[45,89],2);x=r.get('xyz');re=project(k,C,x)if x is not None else[];h=[q['errorPx']for q in re if q['frame']in[60,75]]
 return {'fit':r,'allRows':re,'heldPx':h,'heldGate':bool(r['status']=='accepted' and len(h)==2 and max(h)<=6)}
st=time.monotonic();fits=[fit(keys,v)for v in [0,-1,1]];loo=[fit([k for k in keys if k!=omit])|{'omitted':omit}for omit in keys]
res=[]
for q in fits+loo:
 C=cameras(q);ear=independent_ear(C);r={k:eval_target(k,C)for k in targets}
 res.append({'camera':q,'independentEar':ear,'target':r})
nom=res[0];C=cameras(fits[0]);sensitivity={}
for k in targets:
 rows=[]
 for a in res:
  p=a['target'][k];t=p['triangulation'];rows.append({'cameraOmitted':a['camera'].get('omitted'),'cameraInit':a['camera']['variant'],'cameraGate':a['camera']['cameraGate'],'earHeldGate':a['independentEar']['heldGate'],'targetStatus':t['status'],'heldGate':p['heldGate'],'heldPx':p['heldPx'],'boxM':p['conditionedBox']['boxM']})
 boxes=[np.array(x['boxM'],float)for x in rows if x['boxM']is not None];union=None;expanded=None
 if boxes:
  v=np.stack(boxes);union=np.c_[v[:,:,0].min(0),v[:,:,1].max(0)]
  allv=[]
  for s in [.95,1.05]:
   for z in [-.01,.01]:
    a=pupil[:,None]+s*(union-pupil[:,None]);a[2]+=z;allv.append(a)
  a=np.stack(allv);expanded=np.c_[a[:,:,0].min(0),a[:,:,1].max(0)]
 p=nom['target'][k];qualified=bool(fits[0]['cameraGate'] and nom['independentEar']['heldGate'] and p['triangulation']['status']=='accepted' and p['heldGate'] and p['conditionedBox']['status']=='feasible')
 sensitivity[k]={'records':rows,'applicableQualifiedVariants':sum(x['cameraGate']and x['earHeldGate']and x['targetStatus']=='accepted'and x['heldGate']for x in rows),'conditionalUnionBoxM':None if union is None else union.tolist(),'assumedGaugeExpandedUnionBoxM':None if expanded is None else expanded.tolist(),'nominalAllGates':qualified}
output={'scope':'actual source-only approximate Pilot yaw/scale and visible terminal qualification, no native model readback in this stage','observationSHA':sha(D/'observations.json'),'solverSHA':sha(D/'solve_observations.py'),'sourceRosterSHA':sha(D/'source-roster.json'),'tools':{p:sha(R/p)for p in ('base/qa/render_views.py','base/fit/calibrated_measurements.py')},'conditionalMPerFrontPx':mpp,'eyeOriginConditionalM':pupil.tolist(),'frontInterocularConditionalM':interocular,'trainTargetFrames':train,'heldTargetFrames':held,'nominalCameras':{str(f):C[f].describe()for f in fs},'nominal':nom,'cameraSensitivity':res[1:],'targetSensitivity':sensitivity,'runtimeSec':time.monotonic()-st}
(D/'results/source-result.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
print('camera',fits[0]['yaw_deg'],fits[0]['relative_scale'],fits[0]['rms_px'],fits[0]['max_px'],fits[0]['dataRank'],fits[0]['parameters'],fits[0]['cameraGate'],fits[0]['boundHits'])
print('ear held',nom['independentEar']['heldPx'],nom['independentEar']['heldGate'])
for k in targets:
 p=nom['target'][k];print(k,p['triangulation'],p['heldPx'],p['conditionedBox'],sensitivity[k]['nominalAllGates'],sensitivity[k]['applicableQualifiedVariants'])
print('seconds',output['runtimeSec'])
