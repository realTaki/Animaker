"""Exact readback against the original independent synthetic experiment.
Fails closed on any non-timing numerical or known geometry byte mismatch.
"""
import sys,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;D=Path(sys.argv[1]).resolve()if len(sys.argv)>1 else P
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
e=json.loads((P/'expected-receipt.json').read_text());orig=e['original']
if sha(D/'preregister.json')!=orig['preregisterSHA']or sha(D/'experiment.py')!=e['portableExperimentSHA']:
 raise SystemExit('Wrong protocol or portable experiment source.')
f=json.loads((D/'joint-frozen-candidates.json').read_text());r=json.loads((D/'actual-held-results.json').read_text())
assert f['scriptSHA']==e['portableExperimentSHA'] and f['preregisterSHA']==r['preregisterSHA']==orig['preregisterSHA']
assert r['freezeSHA']==sha(D/'joint-frozen-candidates.json')
assert r['primaryPass']==e['primaryPass'] and r['gates']==e['gates'] and r['grazingSecondaryOppositeMaskNonzero']==e['grazingSecondaryOppositeMaskNonzero']
assert set(p.name for p in D.glob('*.glb'))==set(e['glbSHA'])
bad=[p for p,h in e['glbSHA'].items()if sha(D/p)!=h]
nf=canonical({k:v for k,v in f.items()if k not in e['normalization']['freezeExcludes']})
nr=canonical({k:v for k,v in r.items()if k not in e['normalization']['heldExcludes']})
if bad or nf!=e['normalizedFreezeSHA']or nr!=e['normalizedHeldSHA']:
 print('Mismatch actual GLBs',bad,'normalized frozen',nf,'normalized held',nr)
 raise SystemExit('Exact original replay not established on this environment; preserve evidence and do not silently relax.')
print('Exact replay:',len(e['glbSHA']),'actual GLB bytes, all prereg gates and full normalized frozen/held receipt digests')
print('Normalized frozen',nf,'held',nr)
