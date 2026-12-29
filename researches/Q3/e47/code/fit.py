"""Same native neutral donor and isolated ordinary target silhouettes, matched single-parameter sampled bank."""
from model import *
import subprocess,time
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 src=D/'observations';lock=json.loads((src/'lock.json').read_text());assert lock['eligibleCount']>=1
 assert hfile(src/'neutral-known-private.npz')==lock['privateNeutralSourceCacheSHA'];m=read_cache(src/'neutral-known-private.npz')
 for k,h in lock['actualNeutralAttributeHash'].items():assert ah(m[k])==h
 out=D/'frozen';out.mkdir(exist_ok=False);cases={};banks={};t=time.monotonic();banktime={}
 for arm in ('A','B'):
  t0=time.monotonic();rows=[]
  for lam in LAM:
   p=deformed(m,arm,lam);rows.append({y:mask(draw_isolated(m,p,y,NTRAIN)[0])for y in TRAIN})
  banks[arm]=rows;banktime[arm]=time.monotonic()-t0
 for name,row in lock['actualOpaqueObservations'].items():
  if not row['eligible']:continue
  obs={}
  for y in TRAIN:
   v=row['actualTrainViews'][str(y)];fn=src/v['path'];assert hfile(fn)==v['SHA'];obs[y]=mask(rgb(fn))
  cases[name]={}
  for a,bank in banks.items():
   score=[]
   for lam,b in zip(LAM,bank):
    o={str(y):iou(obs[y],b[y])for y in TRAIN};score.append({'lambda':float(lam),'meanLoss':float(1-np.mean(list(o.values()))),'perViewIoU':o})
   best=min(v['meanLoss']for v in score);ties=[v for v in score if abs(v['meanLoss']-best)<=1e-12];sel=min(ties,key=lambda v:(abs(v['lambda']),v['lambda']))
   q=deformed(m,a,sel['lambda']);fn=out/f'{name}-{a}-P.npy';np.save(fn,q);lf=out/f'{name}-{a}-bank-scores.json';wr(lf,score)
   cases[name][a]={'selected':sel,'exactTieCount':len(ties),'requests':len(score),'sourceCandidatePSHA':hfile(fn),'scoreBankSHA':hfile(lf)}
  print(name,[(a,x['selected'],x['exactTieCount'])for a,x in cases[name].items()],flush=True)
 wr(out/'freeze.json',{'actualOriginalSourceObservationLockSHA':hfile(src/'lock.json'),'protocolSHA':hfile(D/'protocol.md'),'fixedOneScalarCandidateCountEach':len(LAM),'actualSourceSharedCandidateRenderCount':len(LAM)*len(TRAIN)*2,'actualBankRenderSecondsByArm':banktime,'fitElapsedS':time.monotonic()-t,'candidateCases':cases,'truthAuthoredTargetAndHeldNeverRead':True});print('freezeSHA',hfile(out/'freeze.json'))
