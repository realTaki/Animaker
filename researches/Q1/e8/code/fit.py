"""Uses only actual ordinary training RGB + known native dictionary, never acquisition truth files."""
from perspective_model import *
from scipy.stats import qmc
m=Head();lock=json.loads((D/'observations/observation-lock.json').read_text());assert lock['protocolSHA']==sha(D/'protocol.md')
assert not(D/'results/candidate-freeze.json').exists()
if sum(c['qualified']for c in lock['cases'].values())<2:raise SystemExit('source qualification failed; no fit')
t0=time.perf_counter();out={}
for cid,case in lock['cases'].items():
 if not case['qualified']:out[cid]={'qualified':False};continue
 obs=[]
 for row in case['views']:
  f=D/'observations'/row['file'];assert sha(f)==row['rgbSHA'];obs.append(masks(np.asarray(Image.open(f).convert('RGB'))))
 out[cid]={'qualified':True,'arms':{}}
 for arm in 'AB':
  da=2 if arm=='A'else 3;families={};start=time.perf_counter()
  for key in KEYS:
   log=[];cache={}
   hs=qmc.Sobol(da,scramble=True,seed=20261229).random_base2(6)
   ends=qmc.Sobol(da,scramble=True,seed=20261229).random_base2(6);ends[:,0]=1.
   def calc(x):
    x=np.clip(np.asarray(x,float),0,1);h=tuple(x.tolist())
    if h not in cache:
     w,r,d=m.params(arm,x);p=m.points(key,w)
     vv=[]
     for yaw,target in zip(TRAIN,obs):
      a,b=masks(m.rgb(p,yaw,r,d));vv.append((iou(a,target[0]),iou(b,target[1])))
     cache[h]=float(np.mean([1-a+.5*(1-b)for a,b in vv]))
    s=cache[h];log.append({'x':list(h),'loss':s});return s
   for x in np.vstack([hs,ends]):calc(x)
   # Deterministic bounded coordinate sweeps; best center updated immediately.
   for step in (.125,.0625,.03125,.015625,.0078125,.00390625,.001953125,.0009765625):
    before=True
    while before and len(log)<256:
     b=min(log,key=lambda z:z['loss']);prior=b['loss'];x=np.array(b['x'])
     for j in range(da):
      for sign in (-1,+1):
       if len(log)>=256:break
       y=x.copy();y[j]+=sign*step
       calc(y)
     before=min(z['loss']for z in log)<prior
   # If all levels converged early, use deterministic fine local Sobol around best
   # position (same final .00097656 step, not a different solver or hidden score).
   if len(log)<256:
    left=256-len(log);b=min(log,key=lambda z:z['loss']);x=np.array(b['x'])
    for v in qmc.Sobol(da,scramble=True,seed=20261229).random_base2(7)[:left]:
     calc(x+(2*v-1)*.0009765625)
   assert len(log)==256
   b=min(log,key=lambda z:z['loss']);families[key]={'selected':b,'requested':len(log),'uniqueRenderProposals':len(cache),'log':log}
  winner=min(KEYS,key=lambda k:families[k]['selected']['loss']);best=families[winner]['selected']
  w,r,d=m.params(arm,best['x']);p=m.points(winner,w);f=D/f'results/{cid}-{arm}-P.npy';np.save(f,p)
  out[cid]['arms'][arm]={'family':winner,'strength':w,'ratio':r,'distanceM':d,'rho':float(best['x'][2])if arm=='B'else 0.,'normalizedX':best['x'],'loss':best['loss'],'actualCandidatePSHA':sha(f),'requestedProposals':sum(z['requested']for z in families.values()),'uniqueRenderProposals':sum(z['uniqueRenderProposals']for z in families.values()),'familySearch':families,'actualFitWallSeconds':time.perf_counter()-start}
  print(cid,arm,winner,w,r,d,best['loss'],'unique',out[cid]['arms'][arm]['uniqueRenderProposals'],flush=True)
save_json(D/'results/candidate-freeze.json',{'protocolSHA':sha(D/'protocol.md'),'observationLockSHA':sha(D/'observations/observation-lock.json'),'sourceNativeFBXSHA':m.rawSHA,'sourceNativeAtlasSHA':m.textureSHA,'cases':out,'actualWallSeconds':time.perf_counter()-t0})
print('FREEZE',sha(D/'results/candidate-freeze.json'),flush=True)
