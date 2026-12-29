"""One matched actual raster-native control inference; this process does not read author targets, hidden geometry or held pixels."""
from model import *
from scipy.optimize import lsq_linear
import time
assert not (D/'results/candidate-freeze.json').exists()
for path,h in json.loads((D/'source/source-lock.json').read_text()).items():assert sha(path)==h
obs=json.loads((D/'observations/observation-lock.json').read_text());assert sha(D/'protocol.md')==obs['protocolSHA']
m=Model();assert m.rawSHA==obs['sourceOriginalNativeSHA'] and m.textureSHA==obs['sourceTextureSHA'];assert obs['candidateKeyNames']==KEYS
for c in obs['observations']:
 for y in TRAIN:
  for k,q in obs['observations'][c][str(y)].items():
   if k=='rgbSHA':assert sha(D/f'observations/{c}-{y}-rgb.png')==q
   else:assert sha(D/f'observations/{c}-{y}-{k}.png')==q['sha256']
def pool(a,n):return a.reshape(384//n,n,384//n,n).sum((1,3)).astype(float)/n
def metrics(J):
 u,s,v=np.linalg.svd(J,full_matrices=False);mx=s[0]if len(s)else 0
 return {'singularValues':s.tolist(),'numericalRankRelative1e-5':int((s>mx*1e-5).sum())if mx>0 else 0,'effectiveRankAt0_1StepAnd0_1NormalizedPx':int((s>=1).sum()),'individualColumnNorms':np.linalg.norm(J,axis=0).tolist(),'weakestModes':[{KEYS[i]:float(a)for i,a in enumerate(v[k])}for k in range(max(0,len(s)-3),len(s))]}
neutral={y:m.render(m.P,y)['masks']for y in TRAIN}
def observed(case,y,k):return np.asarray(Image.open(D/f'observations/{case}-{y}-{k}.png'))>0
def group_spec(case,arm):
 groups=[]
 for y in TRAIN:
  gg=['silhouette']or[]
  if arm=='B':gg+=['lid','iris','brow']+(['mouth']if y==0 else[])
  for k in gg:
   n=8 if k=='silhouette'else 4;meas=pool(observed(case,y,k),n);ini=pool(neutral[y][k],n)
   active=cv2.dilate(((meas>0)|(ini>0)).astype(np.uint8),np.ones((3,3),np.uint8))>0
   factor=(1 if k=='silhouette'else .5)/np.sqrt(active.sum());groups.append((y,k,n,active,meas[active]*factor,factor))
 return groups
out=[];CF=D/'results/candidates-private';CF.mkdir(exist_ok=True)
for case in ['case01','case02']:
 for arm in ['A','B']:
  start=time.perf_counter();groups=group_spec(case,arm);target=np.concatenate([q[4]for q in groups]);calls=0;diagnostics_calls=0
  def values(w,diagnostic=False):
   global calls,diagnostics_calls
   if diagnostic:diagnostics_calls+=1
   else:calls+=1
   P=m.points(w);a={y:m.render(P,y)['masks']for y in TRAIN}
   return np.concatenate([pool(a[y][k],n)[active]*factor for y,k,n,active,tar,factor in groups])
  def jac(w,f,diagnostic=False):
   J=np.empty((len(f),len(w)));h=.04
   for i,a in enumerate(w):
    if a>=h and a<=1-h:
     q=w.copy();q[i]+=h;r=w.copy();r[i]-=h;J[:,i]=(values(q,diagnostic)-values(r,diagnostic))/(2*h)
    elif a<h:
     q=w.copy();q[i]+=h;J[:,i]=(values(q,diagnostic)-f)/h
    else:
     q=w.copy();q[i]-=h;J[:,i]=(f-values(q,diagnostic))/h
   return J
  def residual(f,w):return np.r_[f-target,.03*w]
  w=np.zeros(len(KEYS));f=values(w);initial=float(residual(f,w)@residual(f,w));hist=[];J_initial=None
  for it in range(8):
   J=jac(w,f);J_initial=metrics(J)if J_initial is None else J_initial
   E=np.vstack([J,.03*np.eye(len(w))]);res=residual(f,w)
   solve=lsq_linear(E,-res,bounds=(-w,1-w),method='bvls',tol=1e-10,max_iter=100)
   assert solve.success and np.isfinite(solve.x).all(),(case,arm,solve.message)
   base=float(res@res);opts=[]
   for scale in [1,.5,.25,.125]:
    q=np.clip(w+scale*solve.x,0,1);a=values(q);er=residual(a,q);opts.append((float(er@er),scale,q,a))
   score,s,q,a=min(opts,key=lambda v:v[0]);hist.append({'it':it,'before':base,'afterBest':score,'scale':s,'accepted':bool(base-score>1e-8),'candidateObjective':[(v[1],v[0])for v in opts]})
   if base-score<=1e-8:break
   w=q;f=a
  assert calls<=193
  # Final rank measurement only, no optimizer accepts further updates.
  finalJ=jac(w,f,True);frozen=metrics(finalJ)
  native=m.points(w)
  p=CF/f'{case}-{arm}-nativeP.npy';np.save(p,native)
  fr={'case':case,'arm':arm,'coefficientOrder':KEYS,'coefficients':w.tolist(),'fitRenderPairs':calls,'postFitRankDiagnosticRenderPairs':diagnostics_calls,'actualRenderedTrainViewsTotal':2*(calls+diagnostics_calls),'runtimeSec':time.perf_counter()-start,'sourceObsLockSHA':sha(D/'observations/observation-lock.json'),'nativeCandidatePSHA':sha(p),'groups':[{'view':y,'group':k,'activeCells':int(active.sum()),'groupScale':factor}for y,k,n,active,tar,factor in groups],'initialObjective':initial,'finalObjective':float(residual(f,w)@residual(f,w)),'iterations':hist,'neutralDataJacobian':J_initial,'finalDataJacobian':frozen}
  out.append(fr);print(case,arm,'actual render pairs',calls,'objective',initial,'->',fr['finalObjective'],'w',np.round(w,4),'rank',J_initial['effectiveRankAt0_1StepAnd0_1NormalizedPx'],frozen['effectiveRankAt0_1StepAnd0_1NormalizedPx'],'s',round(fr['runtimeSec'],2),flush=True)
(D/'results/candidate-freeze.json').write_text(json.dumps({'protocolSHA':sha(D/'protocol.md'),'fitSourceSHA':sha(D/'fit.py'),'actualSourceObservationLockSHA':sha(D/'observations/observation-lock.json'),'cases':out,'truthAccess':'No reads of author target weights/native target P or held images in this script. Final data Jacobian diagnostics after frozen parameter choice.'},indent=2))
print('candidate freeze SHA',sha(D/'results/candidate-freeze.json'),flush=True)
