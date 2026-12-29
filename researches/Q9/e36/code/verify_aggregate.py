"""Independent numerical readback of sealed scalar outputs, no additional interpolation or source call."""
import json,sys,math,hashlib
from pathlib import Path
import numpy as np
D=Path(sys.argv[1]);r=json.loads((D/'result.json').read_text());z=np.load(D/'private-evaluation-errors.npz');risk=z['risk'];q=z['queries']
assert len(q)==4775 and int(risk.sum())==1323
n=0
for a in ('A','B'):
 for label,select in [('full',np.ones(len(q),bool)),('risk',risk)]:
  w=z['weight_'+a][select];p=z['pose_'+a][:,select].ravel();v=r['metrics'][a]
  for arr,key in [(w,'weights_'+label+'_L1'),(p,'pooled_nonrest_pose_'+label+'_mm')]:
   # Independent Python compensated sum and order-statistic check.
   vals=sorted(map(float,arr));N=len(vals);loc=.95*(N-1);i=int(loc);j=min(i+1,N-1);p95=vals[i]*(1-loc+i)+vals[j]*(loc-i)
   observed={'mean':math.fsum(vals)/N,'rms':math.sqrt(math.fsum(x*x for x in vals)/N),'p95':p95,'max':vals[-1]}
   for m,x in observed.items():assert abs(x-v[key][m])<=1e-10,(a,key,m,x,v[key][m]);n+=1
   for pose_i,pose in enumerate(['Xalt20','Yopp25','Zalt15','XZalt15_opp12']):
    if key.startswith('pooled'):
     truth=z['pose_'+a][pose_i,select];exp=r['native_pose_diagnostics'][pose][a][label+'_mm']['rms'];assert abs(math.sqrt(math.fsum(float(x)**2 for x in truth)/len(truth))-exp)<1e-10;n+=1
print(json.dumps({'independent_aggregate_checks':n,'exact_roster_N':len(q),'risk_N':int(risk.sum()),'all_pass':True,'no_refit':True},indent=2))
