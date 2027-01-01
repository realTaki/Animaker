"""Predeclared bounded local response solve; no held source reads."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import lsq_linear
R=Path(__file__).resolve().parent;E=R.parent/'e27'
m=json.loads((R/'measurement.json').read_text());s=json.loads((R/'sensitivity.json').read_text())
assert s['buildCount']==6 and all(x['Pexact'] and x['Iexact'] for x in s['actualForwardParity'])
fit=json.loads((E/'candidate/Fit.json').read_text());p=fit['parameters'];gr=np.array([x['group']for x in m['rows']]);target=np.array([x['observedPx']for x in m['rows']]);b=np.array(s['baseline'])
K=[q['control']for q in s['rows']];A=np.stack([q['delta']for q in s['rows']],axis=1);assert np.isfinite(A).all()
a=np.zeros(len(K))
# Separate domain-boundary objectives. Clip strictly to tested, admissible interval.
for k,group in [('maskTop','topCut'),('maskBack','rearCut')]:
 i=K.index(k);mask=gr==group;d=A[mask,i];y=target[mask]-(b+A@a)[mask]
 if np.linalg.norm(d)>.1:a[i]=np.clip(np.dot(y,d)/np.dot(d,d),0,1)
# Supported anatomical sections only, each region RMS-balanced.
gset=['upperWidth','lowerWidth','upperFore','lowerProfile'];mask=np.isin(gr,gset);ids=[K.index(k)for k in ['temple','foreSet','chinSet']]
w=np.array([1/np.sqrt((gr==g).sum())for g in gr[mask]]);M=A[mask][:,ids]*w[:,None];y=(target-b-A@a)[mask]*w
z=lsq_linear(np.vstack([M,np.eye(len(ids))*.5]),np.r_[y,np.zeros(len(ids))],bounds=(0,1),tol=1e-10,max_iter=50)
assert z.success;a[ids]=z.x
cfg=fit.copy();cfg['parameters']=p.copy()
for i,k in enumerate(K):cfg['parameters'][k]=p[k]+float(a[i])*(s['rows'][i]['applied']-p[k])
assert all(cfg['parameters'][k]==v for k,v in p.items()if k not in K)
pred=b+A@a
stats={g:{'baselineRMS':float(np.sqrt(np.mean((b[gr==g]-target[gr==g])**2))),'predictedRMS':float(np.sqrt(np.mean((pred[gr==g]-target[gr==g])**2)))}for g in dict.fromkeys(gr)}
report={'selected':{k:{'before':p[k],'requested':cfg['parameters'][k],'testedEndpoint':s['rows'][i]['applied'],'fraction':float(a[i])}for i,k in enumerate(K)},'linearPredictedOnly':stats,'solverIterations':int(z.nit),'success':bool(z.success),'actualCandidateNotYetRun':True,'allOtherControlsFixed':True}
(R/'candidate-config.json').write_text(json.dumps(cfg,indent=2));(R/'solution.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

