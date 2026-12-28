import numpy as np,json,hashlib,time,sys
from pathlib import Path
from scipy.optimize import least_squares
q=np.load('study/jaw-input.npz'); obs=json.load(open('study/jaw-observations.json'));S=q['screens'];D=q['Bscreens'];I=q['I'];names=obs['names'];n=len(names)
E=np.unique(np.sort(np.concatenate((I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]),axis=0),axis=1),axis=0)
# Fixed support row readback from baseline exact geometry versus actual stock semantic pixels.
records=[]
for p in obs['observations']:
 i=p['cam'];y=p['row']+.5; e=E[(S[i,E,1].max(1)>y-23)&(S[i,E,1].min(1)<y+23)]
 records.append({**p,'edges':e})
def all_edges(theta,recs):
 out=[]
 # Same single 3D shape across every camera; no independently adjusted silhouette rows.
 screens=S+np.einsum('cvdk,k->cvd',D,theta)
 for r in recs:
  i=r['cam'];y=r['row']+.5; e=r['edges'];a,b=screens[i,e[:,0]],screens[i,e[:,1]]
  good=((a[:,1]<=y)&(b[:,1]>y))|((b[:,1]<=y)&(a[:,1]>y))
  aa=a[good];bb=b[good]
  crossing=aa[:,0]+(y-aa[:,1])*(bb[:,0]-aa[:,0])/(bb[:,1]-aa[:,1])
  out.append((float(np.max(crossing))if r['side'] else float(np.min(crossing))) if len(crossing) else np.nan)
 return np.array(out)
base=all_edges(np.zeros(n),records)
error=np.abs(base-np.array([r['oldPixel']+.5 for r in records]));eligible=(error<=1.5)&np.isfinite(base)
print('qualifying actual CPU/ordinary ID row agreements',int(eligible.sum()),len(records),'median',float(np.nanmedian(error)),'p95',float(np.nanquantile(error,.95)),flush=True)
rec=[r for r,ok in zip(records,eligible) if ok];base=base[eligible]
train=np.asarray([r['fit'] for r in rec]); held=~train; fitrec=[r for r in rec if r['fit']];trgt=np.asarray([r['source']+.5 for r in fitrec])
print('fit',sum(train),'historical regression',sum(held),flush=True)
def score(v):
 return dict(train=float(np.mean(np.abs(v[train]-np.asarray([r['source']+.5 for r in rec])[train]))),regression=float(np.mean(np.abs(v[held]-np.asarray([r['source']+.5 for r in rec])[held]))),per_camera={str(i):float(np.mean(np.abs(v[np.array([r['cam']==i for r in rec])]-np.array([r['source']+.5 for r in rec])[np.array([r['cam']==i for r in rec])]))) for i in sorted(set(r['cam'] for r in rec))})
call=0
def fn(x):
 global call;call+=1
 p=all_edges(x,fitrec)
 if not np.isfinite(p).all():return np.full(len(fitrec)+n,1000.)
 return np.r_[p-trgt,.65*x]
bound=np.array([3,3,4,4,3,4,4,3])
print('old',score(base),flush=True)
if '--preflight' in sys.argv:
 Path('study/jaw-eligible.json').write_text(json.dumps({'eligibleRows':[{k:v for k,v in r.items()if k!='edges'} for r in rec],'eligibilityMetric':'actual exact projected triangle support within 1.5 px of stock ID edge','sourceRegistration':obs['singleSourceDepthRegistrationPx'],'fitCount':int(train.sum()),'regressionCount':int(held.sum()),'old':score(base)},indent=2))
 sys.exit(0)
assert json.load(open('study/jaw-eligible.json'))['eligibleRows']==[{k:v for k,v in r.items()if k!='edges'} for r in rec]
t0=time.time();sol=least_squares(fn,np.zeros(n),bounds=(-bound,bound),loss='soft_l1',f_scale=2.,xtol=1e-7,ftol=1e-7,gtol=1e-7,max_nfev=40,diff_step=.001)
value=all_edges(sol.x,rec); delta=np.einsum('vjk,k->vj',q['Alo'],sol.x);world=np.einsum('vjk,k->vj',q['Bworld'],sol.x)
print('fit',sol.x,'actual max high world mm',max(np.linalg.norm(world,axis=1))*1000,'after',score(value),flush=True)
result=dict(scope='one 8-semantic-control source-side contour solve, same ordinary projected physical mesh, no source interior pixels used as geometry',preregisterSHA=hashlib.sha256(Path('study/jaw-protocol.md').read_bytes()).hexdigest(),solverSHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),registrationPx=obs['singleSourceDepthRegistrationPx'],fitCount=int(train.sum()),regressionCount=int(held.sum()),old=score(base),new=score(value),controlsMM=dict(zip(names,sol.x.tolist())),deltaXYZMetres=[[int(i),row.tolist()]for i,row in enumerate(delta) if np.any(abs(row)>1e-14)],highWorldMaxMM=float(max(np.linalg.norm(world,axis=1))*1000),nfev=sol.nfev,calls=call,runtime=time.time()-t0,diagnosticRows=[{**{k:v for k,v in r.items()if k!='edges'},'oldProjection':float(a),'newProjection':float(b)}for r,a,b in zip(rec,base,value)])
Path('study/jaw-control.json').write_text(json.dumps(result,indent=2))
