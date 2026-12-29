"""One fixed actual source 5-signed-control inverse. No true target key or P/held access.
A measured sparse anterior contour only; B same contour + observed local semantic dimensions."""
from identity_model import *
from measurements import measure
from scipy.optimize import lsq_linear
import time
assert not (D/'results/candidate-freeze.json').exists()
for p,h in json.loads((D/'source/source-lock.json').read_text()).items():assert sha(p)==h
ob=json.loads((D/'observations/observation-lock.json').read_text());assert ob['actualProtocolSHA']==sha(D/'protocol.md')
m=Identity();assert m.rawSHA==ob['sourceNativeFBXSHA']and m.textureSHA==ob['sourceAtlasSHA']and ob['nativeSignedFamilyOrder']==NAMES
def run(w):
 P=m.points(w);r={y:m.render(P,y)for y in TRAIN};alpha={y:int((r[y]['alpha'][r[y]['masks']['outer']]<128).sum())for y in TRAIN};return measure(r[0]['masks'],r[90]['masks']),alpha
def observed(case):
 r=ob['actualSourceCases'][case];o={}
 for y in TRAIN:
  f=r['views'][str(y)];a={}
  for k,q in f.items():
   if k=='actualVisibleWinningAlphaUnder128':continue
   p=D/f'observations/{case}-{y}-{"rgb"if k=="rgbSHA"else k}.png';assert sha(p)==(q if k=='rgbSHA'else q['sha256'])
   if k!='rgbSHA':a[k]=np.asarray(Image.open(p))>0
  o[y]=a
 v=measure(o[0],o[90]);assert v==r['actualTrainSourceMeasurementsPx'];return v,r['qualifiedAlpha']
def rank(J):
 s=np.linalg.svd(J,compute_uv=False);mx=s[0]if len(s)else 0
 return {'singularValues':s.tolist(),'numericalRankRelative1e-5':int((s>mx*1e-5).sum())if mx else 0,'effectiveRankPoint1PxAt0_1Coeff':int((s>=1).sum()),'effectiveRank1PxAt0_1Coeff':int((s>=10).sum()),'columnNormsPerUnit':np.linalg.norm(J,axis=0).tolist(),'sensitivityProxyNotCI':True}
# Known source forward probes only, case-independent, shared actual rendering.
bank=[];t=time.perf_counter();w0=np.zeros(5);nv,na=run(w0);assert nv==json.loads((D/'results/neutral-measurement-qualification.json').read_text())['neutralMeasurementsPx'] and not any(na.values())
bank.append({'family':None,'value':0,'w':w0,'measures':nv,'alpha':na})
for i,k in enumerate(NAMES):
 for x in [-1,-.5,.5,1]:
  w=np.zeros(5);w[i]=x;v,a=run(w);bank.append({'family':k,'value':x,'w':w,'measures':v,'alpha':a})
bankSec=time.perf_counter()-t;assert len(bank)==21
# Explicit neutral data-Jacobian diagnostics independent of targets, source visible measurements only.
nd=[]
for i in range(5):
 wa=np.zeros(5);wb=np.zeros(5);wa[i]=.1;wb[i]=-.1
 nd.append((run(wa),run(wb)))
CF=D/'results/candidates-private';CF.mkdir(exist_ok=True);results=[]
for c in ob['actualSourceCases']:
 target,alphaqual=observed(c);tr={'case':c,'sourceAlphaQualified':alphaqual,'arms':[]}
 if not alphaqual:tr['status']='abstain source opacity';results.append(tr);continue
 outline=[k for k,v in target.items()if k.startswith('outline')and v is not None and nv[k]is not None]
 sem=[k for k,v in target.items()if k.startswith('semantic')and v is not None and nv[k]is not None];assert outline and sem
 for arm in ['A','B']:
  t0=time.perf_counter();groups=[outline]+([sem]if arm=='B'else[]);keys=[k for g in groups for k in g];fac=np.concatenate([np.full(len(g),1/np.sqrt(len(g)))for g in groups]);goal=np.array([target[k]for k in keys]);deferr=0;evals=0;diag=0
  def value(v,a):
   global deferr
   miss=[k for k in keys if v[k] is None]
   if miss or any(a.values()):deferr+=1
   return (np.array([v[k] if v[k]is not None and not any(a.values()) else target[k]+20 for k in keys])-goal)*fac
  bankRows=[]
  for q in bank:
   f=value(q['measures'],q['alpha']);bankRows.append({'family':q['family'],'value':q['value'],'w':q['w'],'residual':f,'dataScore':float(f@f)})
  sort=sorted(bankRows,key=lambda r:r['dataScore']);best=sort[0];w=best['w'].copy();f=best['residual'].copy()
  def R(f,w):return np.r_[f,.02*w]
  def F(w,mode='fit'):
   global evals,diag
   if mode=='fit':evals+=1
   else:diag+=1
   v,a=run(w);return value(v,a)
  def J(w,f,mode='fit'):
   out=np.empty((len(f),len(w)));h=.1
   for i,a in enumerate(w):
    if -1+h<=a<=1-h:
     x=w.copy();x[i]+=h;y=w.copy();y[i]-=h;out[:,i]=(F(x,mode)-F(y,mode))/(2*h)
    elif a<-1+h:
     x=w.copy();x[i]+=h;out[:,i]=(F(x,mode)-f)/h
    else:
     x=w.copy();x[i]-=h;out[:,i]=(f-F(x,mode))/h
   return out
  neutralJ=np.stack([(value(a[0],a[1])-value(b[0],b[1]))/.2 for a,b in nd],axis=1);hist=[];J0=None
  for it in range(10):
   if 21+evals+14>165:break
   j=J(w,f);J0=rank(j)if J0 is None else J0;er=R(f,w);ls=lsq_linear(np.vstack([j,.02*np.eye(5)]),-er,bounds=(-1-w,1-w),method='bvls',tol=1e-10,max_iter=100);assert ls.success
   base=float(er@er);opts=[]
   for scale in [1,.5,.25,.125]:
    q=np.clip(w+scale*ls.x,-1,1);a=F(q);r=R(a,q);opts.append((float(r@r),scale,q,a))
   v,s,q,a=min(opts,key=lambda r:r[0]);hist.append({'it':it,'before':base,'afterBest':v,'step':s,'accepted':bool(base-v>1e-8),'trialObjectives':[(k,l)for k,l,_,_ in opts]})
   if base-v<=1e-8:break
   w=q;f=a
  assert evals+21<=165
  jf=J(w,f,'diag');p=CF/f'{c}-{arm}-P.npy';np.save(p,m.points(w));v,a=run(w)
  rr={'arm':arm,'actualObservedDimensions':keys,'actualOutlineRows':len(outline),'actualSemanticRows':len(sem)if arm=='B'else 0,'commonBankCallsCharged':21,'commonBestProbe':{'family':best['family'],'value':best['value'],'dataScore':best['dataScore']},'nextBestProbeMargin':float(sort[1]['dataScore']-best['dataScore']),'allCommonProbeScores':[{k:(v.tolist()if isinstance(v,np.ndarray)else v)for k,v in q.items()if k not in ['residual','w']}for q in sort],'w':w.tolist(),'candidateSHA':sha(p),'fitPairedCalls':evals,'totalChargedCalls':evals+21,'postFitRankDiagnosticCalls':diag,'oneFinalMeasurementCheckOutsideSolver':True,'elapsedSec':time.perf_counter()-t0,'invalidMeasurementProbeCountIncludingBankAndDiagnostics':deferr,'neutralDataRank':rank(neutralJ),'finalDataRank':rank(jf),'initialDataObjective':best['dataScore'],'finalDataObjective':float(f@f),'actualFinalTrainMeasuresPx':v,'actualFinalTrainAlpha':a,'iterationTrace':hist}
  tr['arms'].append(rr);print(c,arm,'best',best['family'],best['value'],'margin',rr['nextBestProbeMargin'],'fit',np.round(w,5),'rank',rr['neutralDataRank']['numericalRankRelative1e-5'],rr['neutralDataRank']['effectiveRankPoint1PxAt0_1Coeff'],'obj',rr['finalDataObjective'],'calls',rr['totalChargedCalls'],flush=True)
 results.append(tr)
out={'protocolSHA':sha(D/'protocol.md'),'sourceObservationLockSHA':sha(D/'observations/observation-lock.json'),'fitSourceSHA':sha(D/'fit.py'),'commonPhysicalBankRuntimeSec':bankSec,'common21PhysicalBankActualMeasures':[{'family':q['family'],'value':q['value'],'measurementsPx':q['measures'],'alpha':q['alpha']}for q in bank],'neutralRankProbePairedCallsSharedSeparate':10,'cases':results,'noTargetTruthAccess':'Only observed PNG/scalars and known native source basis. No author target P/weights or held masks read.'}
(D/'results/candidate-freeze.json').write_text(json.dumps(out,indent=2));print('actual freeze',sha(D/'results/candidate-freeze.json'),flush=True)
