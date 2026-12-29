"""Prospective fit only after separate final exact root release; blind observations only."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from inverse_solver import Cache
from block_solver import direct_block
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
assert len(sys.argv)==2 and H(D/'FINAL-PREFIT.sha256')==sys.argv[1]
# Outer prereg launcher verifies private evaluator inputs; solver never opens
# source truth or acquisition tables, even to hash. Check only blind and code inputs.
allowed={'blind-admission.json','blind-observations.json','inverse_solver.py','indexed_forward.py','block_solver.py','fit_comparison.py','inverse-input/cache-receipt.json','inverse-input/pure-data.json','inverse-input/native-decoder-73.npz','indexed_owner_raster.so'}
seen=set()
for l in (D/'FINAL-PREFIT.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1)
 if p in allowed:assert H(D/p)==h;seen.add(p)
assert seen==allowed
q=J(D/'blind-admission.json');assert q['source_qualified']and q['source_row_count']==28 and H(D/'blind-observations.json')==q['blind_observations_sha256']
rows=J(D/'blind-observations.json')['cases'];assert len(rows)==28 and all(set(r)=={'id','feature'}for r in rows)
m=Cache();out=[]
with (D/'candidate-progress.jsonl').open('x',buffering=1)as f:
 for i,r in enumerate(rows):
  x=np.asarray(r['feature'],float);assert x.shape==(73,)and np.isfinite(x).all()
  if i%2:cm,rm=direct_block(m,x);ca,ra=m.direct(x)
  else:ca,ra=m.direct(x);cm,rm=direct_block(m,x)
  a={'id':r['id'],'poll_order':'M_then_A'if i%2 else 'A_then_M','A':{'coeff':ca.tolist(),**ra},'M':{'coeff':cm.tolist(),**rm}}
  assert all(a[k]['native_paired_view_calls']<=81 for k in ('A','M'))
  out.append(a);f.write(json.dumps(a,allow_nan=False)+'\n');f.flush()
  print('actual blind source row',r['id'],'trials',ra['native_paired_view_calls'],rm['native_paired_view_calls'],flush=True)
with (D/'candidates.json').open('x')as f:json.dump({'scope':'Blind actual pure native source measurements, no true controls, clip/time or geometry target used by either search.','source_blind_sha256':H(D/'blind-observations.json'),'rows':out},f,indent=2,allow_nan=False);f.write('\n')
