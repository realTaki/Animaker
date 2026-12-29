"""Prospective new actual source feature holdouts under a frozen prior latent face
gauge and frozen horizontal-only source XZ estimates. No native geometry."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.optimize import least_squares
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R))
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import projection_jacobian
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
A=Path(sys.argv[2]);r=json.loads((A/'source-result.json').read_text());d0=json.loads((A/'observations.json').read_text());h=json.loads((A/'source-terminal-diagnostic.json').read_text())
d=json.loads((D/'observations-fresh.json').read_text());assert sha(A/'source-result.json')==d['previousSourceResultSHA']and sha(A/'source-terminal-diagnostic.json')==d['previousHorizontalDiagnosticSHA']and sha(A/'prefit.sha256')==d['previousObservationSHA']
mpp=r['conditionalMPerFrontPx'];origin=np.array(r['eyeOriginConditionalM']);oldfs=d0['roster'];fs=d['frames']
obs={int(k):{a:None if b is None else np.asarray(b,float)for a,b in q.items()}for k,q in d['labels'].items()};targets=list(h['targets'])
def new_camera(f,prior,ear):
 c0=prior['camera'];keys=c0['labels'];shape=c0['shapeRelativeFrontPixels'];aa=-np.asarray(c0['yaw_deg']);sc=np.asarray(c0['relative_scale'])
 loid=np.searchsorted(oldfs,f)-1;hiid=loid+1;assert oldfs[loid]<f<oldfs[hiid]
 low=max(0,min(aa[loid],aa[hiid])-8);high=max(aa[loid],aa[hiid])+8
 x0=np.array([np.interp(f,oldfs,aa),np.log(np.interp(f,oldfs,sc))]);rows=[]
 for k in keys:
  t=obs[f].get(k)
  if t is None:continue
  rows.append((k,np.array(shape[k]),t-obs[f]['near_pupil'],np.hypot(d0['labels'][k]['sigma_px'],d0['labels']['near_pupil']['sigma_px'])))
 if len(rows)<3:return {'frame':f,'cameraGate':False,'why':'<3 visible non-anchor source marks'},None
 def calc(x,weighted=True):
  a,s=np.radians(x[0]),np.exp(x[1]);co,si=np.cos(a),np.sin(a);out=[]
  for _,p,y,sigma in rows:
   e=s*np.array([co*p[0]+si*p[2],-p[1]])-y
   out.extend(e/sigma if weighted else e)
  return np.asarray(out)
 fit=least_squares(calc,x0,bounds=([low,np.log(.92)],[high,np.log(1.08)]),loss='soft_l1',f_scale=2,x_scale='jac',max_nfev=100)
 a,s=fit.x[0],np.exp(fit.x[1]);rr=calc(fit.x,False).reshape(-1,2);ee=np.linalg.norm(rr,axis=1);J=fit.jac.copy();J[:,0]*=180/np.pi
 C=Camera(origin,1280/(s/mpp),yaw=-a,size=(1280,720));px,py=obs[f]['near_pupil'];C.target=origin-C.axes[0]*(px-360)/(s/mpp)+C.axes[1]*(py-640)/(s/mpp)
 earErr=None
 if obs[f]['near_concha_branch_junction']is not None and ear['fit']['status']=='accepted':
  earErr=float(np.linalg.norm(projection_jacobian(C,np.asarray(ear['fit']['xyz']))[0]-obs[f]['near_concha_branch_junction']))
 rank=int(np.linalg.matrix_rank(J));bounded=bool(min(a-low,high-a)<.001 or min(s-.92,1.08-s)<1e-5);monotone=bool(aa[loid]-3<=a<=aa[hiid]+3)
 gate=bool(fit.success and rank==2 and np.sqrt(np.mean(ee**2))<=4 and ee.max()<=8 and not bounded and monotone and (earErr is None or earErr<=6))
 res={'frame':f,'yaw':float(-a),'scale':float(s),'visibleNonAnchorMarks':len(rows),'rmsPx':float(np.sqrt(np.mean(ee**2))),'maxPx':float(ee.max()),'rank':rank,'namedUnitCondition':float(np.linalg.cond(J)),'boundHit':bounded,'betweenOldNeighborsWithin3Deg':monotone,'earIndependentErrorPx':earErr,'cameraGate':gate,'faceRows':[{'name':k,'residualXY':e.tolist(),'errorPx':float(v)}for (k,_,_,_),e,v in zip(rows,rr,ee)],'camera':C.describe()}
 return res,C
t=time.monotonic();variants=[r['nominal']]+r['cameraSensitivity'];out=[]
for i,prior in enumerate(variants):
 cc=[];rows=[];targetEst={}
 for k in targets:
  a=h['targets'][k]['horizontalCameraSensitivity'][i];assert a['cameraOmitted']==prior['camera'].get('omitted')and a['initialization']==prior['camera']['variant']
  targetEst[k]=np.asarray(a['xz'])
 for f in fs:
  q,C=new_camera(f,prior,prior['independentEar']);q['targets']={}
  if C is not None:
   for k,v in targetEst.items():
    x=np.array([v[0],origin[1],v[1]]);p=projection_jacobian(C,x)[0];u=obs[f][k]
    q['targets'][k]={'observedXY':u.tolist(),'frozenHorizontalProjectionX':float(p[0]),'errorXpx':float(p[0]-u[0]),'faceRegisteredVerticalFrontPx':float((u[1]-obs[f]['near_pupil'][1])/q['scale'])}
  rows.append(q)
 priorGate=bool(prior['camera']['cameraGate']and prior['independentEar']['heldGate'])
 result={'priorOmitted':prior['camera'].get('omitted'),'priorInitialization':prior['camera']['variant'],'priorCameraEarGate':priorGate,'freshRows':rows,'freshCameraAllGate':all(q['cameraGate']for q in rows),'frozenTargets':{k:{'xzM':v.tolist(),'heldAbsXPx':[abs(q['targets'][k]['errorXpx'])for q in rows if k in q['targets']],'heldGate':all(q['cameraGate']and k in q['targets']and abs(q['targets'][k]['errorXpx'])<=8 for q in rows)}for k,v in targetEst.items()}}
 out.append(result)
nom=out[0]
final={'scope':'Prospective five fresh feature-only held cameras and frozen X/Z prediction. No native model, no new fitted target, full 3D source remains rejected.','sourceFreshRosterSHA':sha(D/'source-roster.json'),'freshObservationsSHA':sha(D/'observations-fresh.json'),'priorSourceResultSHA':sha(A/'source-result.json'),'priorHorizontalDiagnosticSHA':sha(A/'source-terminal-diagnostic.json'),'sourceToolSHA':sha(R/'base/fit/calibrated_measurements.py'),'priorNominal':nom,'otherPriorVariants':out[1:],'qualifiedVariants':{k:sum(q['priorCameraEarGate']and q['freshCameraAllGate']and q['frozenTargets'][k]['heldGate']for q in out)for k in targets},'runtimeSec':time.monotonic()-t}
(D/'results/fresh-source-qualification.json').write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
for q in nom['freshRows']:
 print(q['frame'],q['yaw'],q['scale'],q['rmsPx'],q['maxPx'],q['earIndependentErrorPx'],q['cameraGate'],{k:round(v['errorXpx'],3)for k,v in q['targets'].items()})
print('fresh',nom['freshCameraAllGate'],nom['frozenTargets'],final['qualifiedVariants'],final['runtimeSec'])
