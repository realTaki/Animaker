"""Read-only adapter of separately source-recovered barycentric arrays; original evaluator and gates unmodified."""
import json, numpy as np, time
from pathlib import Path
import experiment as e
D=Path(__file__).resolve().parent
r=json.load((D/'binding-recovery.json').open())
assert r['valid'] and e.hf(D/'candidate-freeze.json')==r['originalFreezeSHA'] and e.hf(D/'candidate-neutral-private.npz')==r['originalCandidateSHA'] and e.hf(D/'experiment.py')==r['originalCodeSHA']
assert e.hf(D/'recovered-binding-private.npz')==r['recoveredSidecarSHA'] and not (D/'result.json').exists()
orig=e.load_candidates
def load_recovered():
 rec,C=orig();side=np.load(D/'recovered-binding-private.npz')
 for k in ('A','B'):
  b=side[k];assert e.ah(b)==r['recoveryMetrics'][k]['recoveredBarySHA'] and b.shape==(108,3) and max(r['recoveryMetrics'][k]['maxAbsoluteDifference'].values())<=1e-12
  C[k]['B']=b
 return rec,C
e.load_candidates=load_recovered
t=time.monotonic();e.evaluate();print('actual held seconds',time.monotonic()-t,flush=True)

