"""Fit and freeze validation-only selection. Intentionally never reads
known_truth.json or measures TEST metrics."""
from pathlib import Path
import json,hashlib
import numpy as np
from solver import fit,reconstruct,marker_score,outline_score,camera
D=Path(__file__).resolve().parent
data=json.load(open(D/'observed_input.json'));roster=data['roster'];center=np.array(data['origin']);masks=np.load(D/'source_masks.npz')['masks'];nom=np.array([r['nominal']for r in roster]);out={}
for scenario,rec in data['scenarios'].items():
 opt=fit(rec,roster,center);q0=np.zeros(7);q1=np.array(opt['parameters'])
 results={}
 for key,q in [('nominal',q0),('feature',q1)]:
  xyz=reconstruct(rec,roster,center,q);feat=marker_score(rec,roster,center,q,xyz,'val');sil=outline_score(masks,roster,center,q,'val')
  results[key]=dict(q=q.tolist(),correction=camera(nom,q)[1].tolist(),landmarks=xyz,validationFeature=feat,validationOutline=sil)
 a,b=results['nominal'],results['feature'];f0=a['validationFeature'];f1=b['validationFeature'];s0=a['validationOutline'];s1=b['validationOutline']
 gates=dict(checkMean=f1['check']['mean']<=f0['check']['mean']-.05,checkMedian=f1['check']['median']<=f0['check']['median']-.05,cameraMean=f1['camera']['mean']<=f0['camera']['mean']+.10,outlineAll=s1['metrics']['all']['mean']<=s0['metrics']['all']['mean']+.15,outlineRegions=all(s1['metrics'][k]['mean']<=s0['metrics'][k]['mean']+.35 for k in ['upper','middle','lower']),noAdditionalEmptyRows=set(s1['emptyRows']).issubset(set(s0['emptyRows'])))
 selected='feature'if all(gates.values())else 'nominal';out[scenario]=dict(optimizer=opt,models=results,validationGates=gates,selection=selected)
 print(scenario,'q',np.round(q1,3),'validation',f0['check']['mean'],f1['check']['mean'],'sil',s0['metrics']['all']['mean'],s1['metrics']['all']['mean'],'gates',gates,'selected',selected,flush=True)
receipt=dict(scope='TRAIN feature fit and independent VALIDATION angular silhouette/marker gate only. No TEST measures or truth used.',preregisterSHA=hashlib.sha256((D/'preregister.json').read_bytes()).hexdigest(),observedInputSHA=hashlib.sha256((D/'observed_input.json').read_bytes()).hexdigest(),sourceMasksSHA=hashlib.sha256((D/'source_masks.npz').read_bytes()).hexdigest(),solverSHA=hashlib.sha256((D/'solver.py').read_bytes()).hexdigest(),scenarios=out)
(D/'frozen-validation-decisions.json').write_text(json.dumps(receipt,separators=(',',':')))
print('decision freeze',hashlib.sha256((D/'frozen-validation-decisions.json').read_bytes()).hexdigest())
