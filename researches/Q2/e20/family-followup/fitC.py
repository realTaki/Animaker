"""Exactly one categorical+continuous actual source C per eligible case. No author weights/target P or held image reads."""
from pathlib import Path
import sys,json,hashlib,time,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.optimize import lsq_linear
D=Path(__file__).resolve().parent;O=D.parent;sys.path.insert(0,str(O))
from model import Model,KEYS,TRAIN,HELD
from aperture_math import measure_aperture,classify
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (D/'results/C-freeze.json').exists()
lock=json.loads((D/'source/prospective-lock.json').read_text());assert sha(D/'protocol-prospective.md')==lock['prospectiveProtocolSHA'] and sha(O/'protocol.md')==lock['originalProtocolSHA'] and sha(O/'model.py')==lock['nativeBasisSourceSHA'] and sha(O/'observations/observation-lock.json')==lock['originalObservationsSHA']
qual=json.loads((D/'results/aperture-qualification.json').read_text());assert sha(D/'results/aperture-qualification.json')==lock['actualQualificationSHA']
ob=json.loads((O/'observations/observation-lock.json').read_text());fresh=json.loads((D/'observations/fresh-lock.json').read_text());oldB=json.loads((O/'results/candidate-freeze.json').read_text())
m=Model();neutral={y:m.render(m.P,y)for y in TRAIN};nn,nm=measure_aperture(neutral[0]['rgb'],neutral[0]['masks']['silhouette'],neutral[0]['masks']['iris']);assert nn==qual['neutral']['measures']
def fetch(c):
 base0=O if c!='case03'else D;obs=ob['observations'][c]if c!='case03'else fresh['sourceTrainingViews'];out={}
 for y in TRAIN:
  q=obs[str(y)];r={}
  for k,v in q.items():
   label='rgb'if k=='rgbSHA'else k;p=base0/f'observations/{c}-{y}-{label}.png';assert sha(p)==(v if k=='rgbSHA'else v['sha256'])
   r[label]=np.asarray(Image.open(p))if label=='rgb'else np.asarray(Image.open(p))>0
  out[y]={'rgb':r.pop('rgb'),'masks':r}
 return out
def pool(a,n):return a.reshape(384//n,n,384//n,n).sum((1,3)).astype(float)/n
def iou0(a,b):
 u=(a|b).sum();return 1. if u==0 else float((a&b).sum()/u)
def score(a,t,am,tm):
 return float(np.mean([np.mean([iou0(a,b)for a,b in zip(am,tm)]),np.mean([iou0(a[y]['masks']['lid'],t[y]['masks']['lid'])for y in TRAIN]),np.mean([iou0(a[y]['masks']['iris'],t[y]['masks']['iris'])for y in TRAIN])]))
def rank(J):
 if J.shape[1]==0:return {'singularValues':[],'effectiveRank':0,'numericalRank':0}
 s=np.linalg.svd(J,compute_uv=False);return {'singularValues':s.tolist(),'effectiveRank':int((s>=1).sum()),'numericalRank':int((s>s[0]*1e-5).sum())if s[0]>0 else 0}
out=[];CF=D/'results/candidate-private';CF.mkdir(exist_ok=True);prior={k:qual['actualKnownNativeBasisEndpoint'][k]['classification']['class']for k in ['EYE_BIG','EYE_Narrowed1','EYE_Narrowed2','EYE_close']}
for c in ('case01','case02','case03'):
 ts=time.perf_counter();target=fetch(c);meas,tm=measure_aperture(target[0]['rgb'],target[0]['masks']['silhouette'],target[0]['masks']['iris']);cl=classify(meas,nn);klass=cl['class'];rec={'case':c,'sourceApertureMeasures':meas,'sourceApertureClass':cl,'knownNativeClasses':prior,'scope':'actual train source visible aperture only; previous cases historical regression, fresh actual separate author pose if eligible'}
 if c!='case03':assert cl==qual['actualTrainSourceCases'][c]['classification'] and meas==qual['actualTrainSourceCases'][c]['measures']
 if klass not in ['open','closed']:
  rec.update(status='abstain asymmetric or ambiguous observed aperture',fitRenderPairs=0,selectionRenderPairs=0,elapsedSec=time.perf_counter()-ts);out.append(rec);print(c,rec['status'],cl,flush=True);continue
 group=[]
 for y in TRAIN:
  for k in ['silhouette','lid','iris','brow']+(['mouth']if y==0 else[]):
   n=8 if k=='silhouette'else 4;me=pool(target[y]['masks'][k],n);ini=pool(neutral[y]['masks'][k],n);active=cv2.dilate(((me>0)|(ini>0)).astype(np.uint8),np.ones((3,3),np.uint8))>0;fac=(1 if k=='silhouette'else .5)/np.sqrt(active.sum());group.append((y,k,n,active,me[active]*fac,fac))
 tar=np.concatenate([q[4]for q in group])
 def fv(a):return np.concatenate([pool(a[y]['masks'][k],n)[ac]*fac for y,k,n,ac,me,fac in group])
 def R(f,w):return np.r_[f-tar,.03*w]
 r0=R(fv(neutral),np.zeros(len(KEYS)));ini=float(r0@r0)
 if c!='case03':assert abs(ini-next(q['initialObjective']for q in oldB['cases']if q['case']==c and q['arm']=='B'))<1e-12
 selection_calls=0;fit_calls=0;diag_calls=0
 def render(w,mode):
  global selection_calls,fit_calls,diag_calls
  if mode=='select':selection_calls+=1
  elif mode=='diag':diag_calls+=1
  else:fit_calls+=1
  p=m.points(w);a={y:m.render(p,y)for y in TRAIN};ma,mm=measure_aperture(a[0]['rgb'],a[0]['masks']['silhouette'],a[0]['masks']['iris']);return a,classify(ma,nn),mm
 sel=[(None,0,np.zeros(len(KEYS)),neutral,klass,score(neutral,target,nm,tm))]if klass=='open'else[];proposals=[]
 for key in prior:
  if prior[key]!=klass:continue
  for v in [.25,.5,.75,1.]:
   w=np.zeros(len(KEYS));w[KEYS.index(key)]=v;a,k,am=render(w,'select');ss=score(a,target,am,tm)
   proposals.append({'key':key,'strength':v,'sourceClass':k,'score':ss,'eligible':k['class']==klass})
   if k['class']==klass:sel.append((key,v,w,a,k['class'],ss))
 rec['branchProposals']=proposals
 if not sel:
  rec.update(status='abstain no eligible native family',selectionRenderPairs=selection_calls,fitRenderPairs=0,elapsedSec=time.perf_counter()-ts);out.append(rec);continue
 bests={}
 for v in sel:
  if v[0]not in bests or v[-1]>bests[v[0]][-1]:bests[v[0]]=v
 ranked=sorted(bests.values(),key=lambda a:-a[-1]);best=ranked[0];margin=None if len(ranked)==1 else float(best[-1]-ranked[1][-1]);rec['branchDistinctScoreMargin']=margin;rec['branchBest']={'key':best[0],'strength':best[1],'score':best[-1]};rec['otherBranchBest']=[{'key':v[0],'strength':v[1],'score':v[-1]}for v in ranked[1:]]
 if margin is not None and margin<.02:
  rec.update(status='abstain source family member ambiguity',selectionRenderPairs=selection_calls,fitRenderPairs=0,elapsedSec=time.perf_counter()-ts);out.append(rec);print(c,rec['status'],margin,flush=True);continue
 allowed=['A','E','O','eyebrows_top','eyebrows_under']+(['PUPIL_round']if klass=='open'else[])+([best[0]]if best[0]else[])
 idx=np.array([i for i,k in enumerate(KEYS)if k in allowed]);w=best[2].copy();f=fv(best[3]);hist=[];J0=None
 def F(w,mode):
  a,k,mm=render(w,mode);return fv(a),k
 def J(w,f,mode):
  j=np.empty((len(f),len(idx)));h=.04
  for a,i in enumerate(idx):
   if w[i]>=h and w[i]<=1-h:
    q=w.copy();q[i]+=h;r=w.copy();r[i]-=h;j[:,a]=(F(q,mode)[0]-F(r,mode)[0])/(2*h)
   elif w[i]<h:
    q=w.copy();q[i]+=h;j[:,a]=(F(q,mode)[0]-f)/h
   else:
    q=w.copy();q[i]-=h;j[:,a]=(f-F(q,mode)[0])/h
  return j
 for it in range(8):
  if selection_calls+fit_calls+2*len(idx)+4>193:break
  j=J(w,f,'fit');J0=rank(j)if J0 is None else J0;res=R(f,w);reg=np.eye(len(KEYS))[:,idx]*.03
  solve=lsq_linear(np.vstack([j,reg]),-res,bounds=(-w[idx],1-w[idx]),method='bvls',tol=1e-10,max_iter=100);assert solve.success
  base=float(res@res);opts=[];allopts=[]
  for scale in [1,.5,.25,.125]:
   q=w.copy();q[idx]=np.clip(w[idx]+scale*solve.x,0,1);a,k=F(q,'fit');e=R(a,q);v=float(e@e);allopts.append({'scale':scale,'obj':v,'class':k['class']})
   if k['class']==klass:opts.append((v,scale,q,a,k))
  if not opts:hist.append({'it':it,'before':base,'accepted':False,'steps':allopts});break
  v,s,q,a,k=min(opts,key=lambda v:v[0]);hist.append({'it':it,'before':base,'afterBest':v,'scale':s,'accepted':bool(base-v>1e-8),'steps':allopts})
  if base-v<=1e-8:break
  w=q;f=a
 assert selection_calls+fit_calls<=193
 finalJ=J(w,f,'diag');p=CF/f'{c}-C-nativeP.npy';np.save(p,m.points(w));rr=m.render(m.points(w),0);rm,_=measure_aperture(rr['rgb'],rr['masks']['silhouette'],rr['masks']['iris']);last=classify(rm,nn);assert last['class']==klass
 rec.update(status='fit',allowedKeys=allowed,coefficients=w.tolist(),initialNeutralBObjective=ini,selectedInitialBObjective=float(R(fv(best[3]),best[2])@R(fv(best[3]),best[2])),finalBObjective=float(R(f,w)@R(f,w)),selectionRenderPairs=selection_calls,fitRenderPairs=fit_calls,postFitRankDiagnosticRenderPairs=diag_calls,elapsedSec=time.perf_counter()-ts,iterations=hist,initialRestrictedRank=J0,finalRestrictedRank=rank(finalJ),actualFinalApertureClass=last,actualFinalApertureMeasures=rm,nativeCandidatePSHA=sha(p),note='additional one final front-only observation check outside fit calls, no update')
 out.append(rec);print(c,'selected',best[0],best[1],'margin',margin,'w',np.round(w,4),'calls',selection_calls,fit_calls,'class',klass,'obj',ini,rec['finalBObjective'],flush=True)
(D/'results/C-freeze.json').write_text(json.dumps({'prospectiveProtocolSHA':sha(D/'protocol-prospective.md'),'oldObservationLockSHA':sha(O/'observations/observation-lock.json'),'freshObservationLockSHA':sha(D/'observations/fresh-lock.json'),'freshSourcePrelockSHA':sha(D/'source/fresh-source-lock.json'),'fitSourceSHA':sha(D/'fitC.py'),'apertureCoreSHA':sha(D/'aperture_math.py'),'cases':out,'truthAccess':'No author target positions, actual weights, or held source observations read by this fitter. Prior original B only initial normalized objective parity for exact same observations.'},indent=2))
print('C freeze SHA',sha(D/'results/C-freeze.json'),flush=True)
