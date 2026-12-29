"""One bounded fixed native W calibration, only actual train pose states."""
from native import *
from tracks import setup,observations,V,G
from scipy.optimize import lsq_linear
import time
t0=time.monotonic();s=load(D/'source-native.glb');a=load(D/'A-native.glb');ids=V['ids'][V['ok']];j=np.searchsorted(a['ids'],ids);active=ids[(a['W'][j,0]>.005)&(a['W'][j,1]>.005)];assert len(active)==45
tracks,act,rs,ra,ms,ma=setup(s,a,active);config=json.load(open(D/'clips.json'));train=list(config['train']);assert train==['T1','T2','T3','T4']
rows=[];ys=[];details={};raw=[];desired=[]
for clip in train:
 obs=observations(s,a,tracks,clip,rs,ra,ms,ma,act);details[clip]={}
 for k,u in obs.items():
  A=u['A'];y=u['residual'].ravel();scale=np.sqrt(len(u['residual'])*len(train)*2);rows.append(A/scale);ys.append(y/scale);raw.append(A);desired.append(y);details[clip][k]={'beforeRMSmm':float(np.sqrt(np.mean(np.sum(u['residual']**2,axis=1)))),'samples':len(u['residual'])}
X=np.vstack(rows);Y=np.concatenate(ys);sv=np.linalg.svd(X,compute_uv=False);rank=np.linalg.matrix_rank(X);cond=sv[0]/sv[-1]
r={'scope':'One bounded LS on source-assisted true actual native train motion only and fixed rest tracks. No held pose read/render/fit. No geometry changes.','actualTrainingNames':train,'actualDataRank':int(rank),'actualDataCondition':float(cond),'actualActivePhysicalVertices':active.tolist(),'actualStateGroups':details,'actualInitialObjectiveRMSMm':float(np.linalg.norm(Y)),'qualified':bool(rank==len(active) and cond<=30)}
if not r['qualified']:
 (D/'fit-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r);sys.exit(0)
# Additional regularizer, same fixed native graph and scalar owner.
ed=np.unique(np.sort(np.vstack([a['F'][:,[0,1]],a['F'][:,[1,2]],a['F'][:,[2,0]]]),axis=1),axis=0)
dd=[];own={int(i):j for j,i in enumerate(act)}
for i,j in ed:
 if i in own or j in own:
  v=np.zeros(len(act))
  if i in own:v[own[i]]=1
  if j in own:v[own[j]]=-1
  dd.append(v)
E=np.array(dd);XX=np.vstack([X,6*np.eye(len(act))/np.sqrt(len(act)),10*E/np.sqrt(len(E))]);YY=np.r_[Y,np.zeros(len(act)+len(E))]
lo=-np.minimum(.06,a['W'][act,1]);hi=np.minimum(.06,a['W'][act,0])
t=time.monotonic();z=lsq_linear(XX,YY,bounds=(lo,hi),method='bvls',max_iter=100,tol=1e-11);dur=time.monotonic()-t;assert z.success and np.isfinite(z.x).all()
for clip in train:
 obs=observations(s,a,tracks,clip,rs,ra,ms,ma,act)
 for k,u in obs.items():
  e=u['residual'].ravel()-u['A']@z.x;details[clip][k]['afterPredictedRMSmm']=float(np.sqrt(np.mean(np.sum(e.reshape(-1,3)**2,axis=1))))
r.update({'actualSingleSolverStatus':int(z.status),'actualSingleSolveIterations':int(z.nit),'actualSolveWallSeconds':dur,'actualFinalPredictedDataRMSMm':float(np.linalg.norm(Y-X@z.x)),'actualMaxAbsoluteWeightTransfer':float(abs(z.x).max()),'actualMeanAbsoluteWeightTransfer':float(abs(z.x).mean()),'actualRegularizerEdgeCount':len(E),'actualTrainingStateGroups':details,'actualNativeExport':weight_copy(D/'A-native.glb',D/'B-native.glb',z.x,active)})
r['actualFitWallSeconds']=time.monotonic()-t0
np.savez_compressed(D/'candidate-private.npz',active=active,delta=z.x)
(D/'fit-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items()if k not in ['actualStateGroups','actualTrainingStateGroups','actualActivePhysicalVertices']})
