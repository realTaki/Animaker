"""Matched source-observation-only native viseme free mixing vs one category.
Both methods share same dictionary bank and same actual initial coefficients; no truth-private access."""
from oral_model import *
from scipy.optimize import lsq_linear
import time
assert not (D/'results/candidate-freeze.json').exists()
for p,h in json.loads((D/'source/source-lock.json').read_text()).items():assert sha(p)==h
ob=json.loads((D/'observations/observation-lock.json').read_text());assert ob['protocolSHA']==sha(D/'protocol.md')
m=Oral();assert m.k==ob['actualSourceRoster'] and m.m.rawSHA==ob['actualNativeSourceFBXSHA']
def pool(v,n):return v.reshape(384//n,n,384//n,n).sum((1,3)).astype(float)/n
def observed(c,y):
 q=ob['sourceObservedCases'][c][str(y)];a={}
 for k,v in q.items():
  n='rgb'if k=='rgbSHA'else k;p=D/f'observations/{c}-{y}-{n}.png';assert sha(p)==(v if k=='rgbSHA'else v['sha256'])
  if n!='rgb':a[n]=np.asarray(Image.open(p))>0
 return a
neutral={y:m.render(m.P,y)['masks']for y in TRAIN}
CF=D/'results/candidates-private';CF.mkdir(exist_ok=True);res=[]
weights={'outer':.5,'mouth_dark':1.,'visible_mouth_union':.5,'visible_teeth':.75,'visible_tongue':.75}
def rank(J):
 s=np.linalg.svd(J,compute_uv=False);return {'singularValues':s.tolist(),'numericalRankRelative1e-5':int((s>s[0]*1e-5).sum())if len(s)and s[0]>0 else 0,'individualColumnNorms':np.linalg.norm(J,axis=0).tolist()}
for case in ob['sourceObservedCases']:
 ts=time.perf_counter();gt={y:observed(case,y)for y in TRAIN};groups=[]
 for y in TRAIN:
  yy,xx=np.ogrid[:384,:384];a=np.sin(np.radians(y));cx=192-48*a;hw=115-45*abs(a);roi=(yy>=140)&(yy<285)&(xx>=cx-hw)&(xx<cx+hw)
  for k,z in weights.items():
   n=8 if k=='outer'else 4;t=pool(gt[y][k],n);v=pool(neutral[y][k],n)
   active=cv2.dilate(((t>0)|(v>0)).astype(np.uint8),np.ones((3,3),np.uint8))>0 if k=='outer'else pool(roi,n)>0;fac=z/np.sqrt(active.sum());groups.append((y,k,n,active,t[active]*fac,fac))
 target=np.concatenate([q[4]for q in groups])
 def vec(z):return np.concatenate([pool(z[y][k],n)[ac]*fac for y,k,n,ac,t,fac in groups])
 def pred(w):
  P=m.points(w);return vec({y:m.render(P,y)['masks']for y in TRAIN})
 def R(f,w):return np.r_[f-target,.005*w]
 N=len(m.k);w0=np.zeros(N);f0=vec(neutral);bank=[{'mode':None,'strength':0.,'dataScore':float(np.sum((f0-target)**2)),'w':w0,'f':f0}]
 calls_bank=1
 for i,k in enumerate(m.k):
  for v in [.25,.5,.75,1.]:
   w=np.zeros(N);w[i]=v;f=pred(w);calls_bank+=1;bank.append({'mode':k,'strength':v,'dataScore':float(np.sum((f-target)**2)),'w':w,'f':f})
 assert calls_bank==57
 rankm={}
 for q in bank:
  k=q['mode']
  if k not in rankm or q['dataScore']<rankm[k]['dataScore']:rankm[k]=q
 ranked=sorted(rankm.values(),key=lambda x:x['dataScore']);best=ranked[0];gap=float(ranked[1]['dataScore']-best['dataScore']);bankSec=time.perf_counter()-ts
 br={'case':case,'actualCommonBankCallsChargedEach':calls_bank,'actualCommonBankPhysicallyRenderedUniquePerCase':calls_bank,'actualCommonBankRuntimeSec':bankSec,'commonInitialMode':best['mode'],'commonInitialStrength':best['strength'],'commonInitialDataScore':best['dataScore'],'distinctModeMargin':gap,'commonAllModeMinDataScores':[{k:v for k,v in q.items()if k not in ['w','f']}for q in ranked],'all57ObservedHypotheses':[{k:v for k,v in q.items()if k not in ['w','f']}for q in bank],'groups':[{'view':y,'group':k,'activeCells':int(active.sum()),'factor':fac}for y,k,n,active,t,fac in groups],'arms':[]}
 for arm in ['A','B']:
  start=time.perf_counter()
  if arm=='B'and gap<.001:br['arms'].append({'arm':arm,'status':'abstain ambiguous actual mode','fitCalls':0,'totalChargedPairedRenderCalls':calls_bank,'elapsedSec':0});continue
  idx=np.arange(N)if arm=='A'else np.array([m.k.index(best['mode'])]if best['mode']is not None else [],int)
  w=best['w'].copy();f=best['f'].copy();hist=[];calls=0;diag=0;J0=None
  def F(q,mode='fit'):
   global calls,diag
   if mode=='fit':calls+=1
   else:diag+=1
   return pred(q)
  def J(w,f,mode='fit'):
   j=np.empty((len(f),len(idx)));h=.04
   for a,i in enumerate(idx):
    if w[i]>=h and w[i]<=1-h:
     u=w.copy();u[i]+=h;v=w.copy();v[i]-=h;j[:,a]=(F(u,mode)-F(v,mode))/(2*h)
    elif w[i]<h:
     u=w.copy();u[i]+=h;j[:,a]=(F(u,mode)-f)/h
    else:
     u=w.copy();u[i]-=h;j[:,a]=(f-F(u,mode))/h
   return j
  init=float(R(f,w)@R(f,w))
  if len(idx):
   for it in range(8):
    if calls_bank+calls+2*len(idx)+4>320:break
    j=J(w,f);J0=rank(j)if J0 is None else J0;er=R(f,w);reg=np.eye(N)[:,idx]*.005;ls=lsq_linear(np.vstack([j,reg]),-er,bounds=(-w[idx],1-w[idx]),method='bvls',tol=1e-10,max_iter=100);assert ls.success
    base=float(er@er);options=[]
    for s in [1,.5,.25,.125]:
     q=w.copy();q[idx]=np.clip(w[idx]+s*ls.x,0,1);ff=F(q);r=R(ff,q);options.append((float(r@r),s,q,ff))
    val,s,q,ff=min(options,key=lambda x:x[0]);hist.append({'it':it,'before':base,'afterBest':val,'step':s,'accepted':bool(base-val>1e-8),'trialObjectives':[(a,b)for a,b,_,_ in options]})
    if base-val<=1e-8:break
    w=q;f=ff
  jf=J(w,f,'diag')if len(idx)else np.empty((len(f),0));p=m.points(w);out=CF/f'{case}-{arm}-P.npy';np.save(out,p)
  rr={'arm':arm,'status':'fit','activeParameterCount':len(idx),'coefficients':w.tolist(),'exactCandidatePSHA':sha(out),'commonInitialObjective':init,'actualFinalObjective':float(R(f,w)@R(f,w)),'actualFinalDataOnly':float(np.sum((f-target)**2)),'fitCalls':calls,'totalChargedPairedRenderCalls':calls_bank+calls,'postFitRankDiagnosticPairedCalls':diag,'elapsedSecExcludingCommonBank':time.perf_counter()-start,'iterations':hist,'initialDataRank':J0,'finalDataRank':rank(jf)}
  br['arms'].append(rr);print(case,arm,'common',best['mode'],best['strength'],'margin',gap,'calls',calls_bank,calls,'coeff',np.round(w,5),'obj',init,rr['actualFinalObjective'],flush=True)
 res.append(br)
freeze={'actualProtocolSHA':sha(D/'protocol.md'),'sourceObservationLockSHA':sha(D/'observations/observation-lock.json'),'fitSourceSHA':sha(D/'fit.py'),'nativeDictionaryKeys':m.k,'cases':res,'truthAccess':'No target native P or target key value read. Common bank from authorized original source native prior, actual visible target train pixels only. All actual held evaluation after freeze.'}
(D/'results/candidate-freeze.json').write_text(json.dumps(freeze,indent=2));print('actual freeze',sha(D/'results/candidate-freeze.json'),flush=True)
