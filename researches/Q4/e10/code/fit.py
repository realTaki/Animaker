"""Estimator only reads sealed ordinary training RGB and neutral-native rig. No source clip archive/target P/labels or held."""
from ear_model import *
import subprocess
def load_cache(path):
 with np.load(path,allow_pickle=False)as z:
  m={k:z[k]for k in ('B','parents','L','J','W','hostP','hostF','hostUV','hostMAT')}
  m['ear']={k:z[j]for k,j in [('P','earP'),('T','earT'),('TU','earUV')]};m['names']=z['names'].tolist()
  m['neu']=dict(zip(NAMES,z['neutral']));m['tex']=[z['texture0'],z['texture1']]
 return m
def image(path):return np.asarray(Image.open(path).convert('RGB'))
def search(evaluate,arm):
 # shared 49 coarse seeds; 7 x 8 joint planar proposals at predeclared successive steps, then matched 168 requests.
 axes=YIDX if arm=='B'else np.arange(6);best=(float('inf'),None)
 def test(x):
  nonlocal best
  q=np.clip(np.asarray(x,float),LO,HI);v=evaluate(q)
  if v<best[0]-1e-14:best=(v,q.copy())
 for i in np.linspace(-120.,120.,7):
  for j in np.linspace(-120.,120.,7):
   x=ZERO.copy();x[YIDX]=[i,j];test(x)
 for step in (20.,10.,5.,2.5,1.25,.625,.3125):
  center=best[1].copy()
  for a,b in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
   x=center.copy();x[YIDX]+=step*np.array([a,b]);test(x)
 shared=best[0];center0=best[1].tolist()
 # Both use all 168 remaining requests; A=14 sweeps of 12, B=42 sweeps of 4.
 step=5.
 for sweep in range(168//(2*len(axes))):
  base_val=best[0];center=best[1].copy()
  for k in axes:
   for sign in (-1.,1.):
    x=center.copy();x[k]+=step*sign;test(x)
  if best[0]>=base_val-1e-14:step=max(step/2,.01953125)
 return best[1],best[0],shared,center0
if __name__=='__main__':
 public=D/'train';assert (public/'lock.json').exists();subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 lock=json.loads((public/'lock.json').read_text());assert lock['eligibleCount']>=4
 assert sha((public/'neutral-native-rig.npz').read_bytes())==lock['sourceNativeRigSHA']
 m=load_cache(public/'neutral-native-rig.npz');cs={y:cache(m,y,TRAIN_N)for y in TRAIN};ns={y:image(public/f'neutral-{y:+d}.png')for y in TRAIN}
 for y in TRAIN:assert sha((public/f'neutral-{y:+d}.png').read_bytes())==lock['neutral'][str(y)]
 out=D/'frozen';out.mkdir(exist_ok=False);cases={}
 for name,row in lock['observations'].items():
  if not row['eligible']:continue
  obs={}
  for y in TRAIN:
   q=row['ordinaryTrainViews'][str(y)];fn=public/q['path'];assert sha(fn.read_bytes())==q['sha'];obs[y]=image(fn)
  cases[name]={};armcache={}
  for arm in ('A','B'):
   log=[];bank={};t=time.monotonic()
   def evaluate(x):
    key=tuple(x.tolist());cached=key in bank
    if not cached:
     p=pos(m,x);bank[key]=float(np.mean([obs_loss(render(m,p,cs[y])[0],obs[y],ns[y])for y in TRAIN]))
    log.append({'x':list(key),'loss':bank[key],'reusedWithinArm':cached});return bank[key]
   x,v,s,c=search(evaluate,arm);assert len(log)==273 and len(x)==6 and (arm=='A'or np.all(x[[0,2,3,5]]==0))
   np.save(out/f'{name}-{arm}-P.npy',pos(m,x))
   write_json(out/f'{name}-{arm}-proposals.json',log)
   cases[name][arm]={'offsets':x.tolist(),'trainLoss':v,'sharedSeedLoss':s,'sharedSeedOffsets':c,'requested':len(log),'unique':len(bank),'elapsedSeconds':time.monotonic()-t,'candidatePSHA':sha((out/f'{name}-{arm}-P.npy').read_bytes()),'proposalsSHA':sha((out/f'{name}-{arm}-proposals.json').read_bytes())}
   print(name,arm,'loss',v,'requests/unique',len(log),len(bank),'seconds',cases[name][arm]['elapsedSeconds'],flush=True)
  assert cases[name]['A']['sharedSeedLoss']==cases[name]['B']['sharedSeedLoss'] and cases[name]['A']['sharedSeedOffsets']==cases[name]['B']['sharedSeedOffsets']
 write_json(out/'freeze.json',{'sourceTrainingLockSHA':sha((public/'lock.json').read_bytes()),'protocolSHA':sha((D/'protocol.md').read_bytes()),'armCases':cases,'sourceTargetTruthAndHeldNotRead':True})
 print('freeze SHA',sha((out/'freeze.json').read_bytes()))
