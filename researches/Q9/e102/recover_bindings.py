"""Source-only deterministic Q9/e102 missing frozen barycentric serialization recovery. No candidate regeneration."""
import numpy as np, json, time
from pathlib import Path
import experiment as e
D=Path(__file__).resolve().parent
assert e.hf(D/'candidate-freeze.json')=='2444ff6006d393bb3368ede8c9b8073ffd82667162d5d3c4a6feb9bbd45e330f'
assert not (D/'recovered-binding-private.npz').exists()
rec=json.load((D/'candidate-freeze.json').open());q=np.load(D/'candidate-neutral-private.npz')
assert e.hf(D/'candidate-neutral-private.npz')==rec['privateCandidateSHA']
assert rec['decodedTargetFieldsBeforeFreeze']==0
s=e.load(False)
assert all(e.ah(s[k])==rec['source'][k]for k in rec['source']) and not s['fields']
out={};metrics={}
for arm in ('A','B'):
 x={k.removeprefix(arm+'_'):q[k]for k in q.files if k.startswith(arm+'_')}
 assert all(e.ah(v)==rec[arm]['arraySHA'][k]for k,v in x.items())
 assert 'B' not in x and isinstance(rec[arm]['B'],int)
 P=x['P'];M=x['M'];bary=np.zeros((len(P),3));conds=[]
 pin={i:int(v)for i,v in enumerate(x['orig'])if v>=0}
 for i,(p,j) in enumerate(zip(P,M)):
  t=s['t'][j];v=s['p'][t];E=np.column_stack([v[1]-v[0],v[2]-v[0]])
  coeff,_,rank,svals=np.linalg.lstsq(E,p-v[0],rcond=None)
  assert rank==2 and svals[-1]>0 and svals[0]/svals[-1]<1e9,(arm,i,'nonunique source map')
  conds.append(float(svals[0]/svals[-1]))
  if i in pin:
   assert pin[i] in t;bary[i]=[float(a==pin[i])for a in t]
  else:bary[i]=np.r_[1-coeff.sum(),coeff]
 assert np.max(abs(bary.sum(1)-1))<=1e-14 and bary.min()>=-1e-12 and bary.max()<=1+1e-12
 p2=e.bary_interp(s['p'],s['t'],M,bary);w2=np.maximum(e.bary_interp(s['w'],s['t'],M,bary),0);uv2=e.uv_assign(s,P,x['T'],M,bary,pin)
 errs={k:float(np.max(np.abs(a-b)))for k,a,b in [('P',p2,P),('W',w2,x['W']),('UV',uv2,x['UV'])]}
 assert max(errs.values())<=1e-12,(arm,errs)
 out[arm]=bary;metrics[arm]={'recoveredBarySHA':e.ah(bary),'maxAbsoluteDifference':errs,'worstSourceTriangleCondition':max(conds),'minimumRecoveredWeight':float(bary.min()),'pins':len(pin)}
np.savez_compressed(D/'recovered-binding-private.npz',**out)
e.wr(D/'binding-recovery.json',{'scope':'Unique neutral bary reconstruction from exact originally selected source triangle M and frozen P, exact one-hot protected pins. Original candidate arrays unchanged. First evaluator decoded source dP but raised before first candidate metric due omitted B serialization; no target used in this recovery.','originalFreezeSHA':e.hf(D/'candidate-freeze.json'),'originalCandidateSHA':rec['privateCandidateSHA'],'originalCodeSHA':e.hf(D/'experiment.py'),'originalHeldErrorSHA':e.hf(D/'held-first.err'),'recoveryScriptSHA':e.hf(__file__),'recoveredSidecarSHA':e.hf(D/'recovered-binding-private.npz'),'recoveryMetrics':metrics,'valid':True})
print(json.dumps(metrics,indent=2),flush=True)

