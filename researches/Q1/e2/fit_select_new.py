"""Logical TRAIN/VALIDATION only selection. No truth.json reading or TEST
metrics; all source files present. Freeze old gate and extended abstention
decisions before evaluator reads known true yaw."""
from pathlib import Path
import json,hashlib
import numpy as np
from solver import fit,reconstruct,marker_score,outline_score,camera
D=Path(__file__).resolve().parent;pr=json.load(open(D/'preregister.json'));source=json.load(open(D/'source-freeze.json'));assert source['preregisterSHA']==hashlib.sha256((D/'preregister.json').read_bytes()).hexdigest()
assert source['solverSHA']==hashlib.sha256((D/'solver.py').read_bytes()).hexdigest()
OUT={}
for seed in pr['source_seeds']:
 p=D/f'seed-{seed}';d=json.load(open(p/'observed.json'));assert hashlib.sha256((p/'observed.json').read_bytes()).hexdigest()==source['sources'][str(seed)]['observed.json'];assert hashlib.sha256((p/'masks.npz').read_bytes()).hexdigest()==source['sources'][str(seed)]['masks.npz'];roster=d['roster'];center=np.array(d['origin']);masks=np.load(p/'masks.npz')['masks'];nom=np.array([r['nominal']for r in roster]);OUT[str(seed)]={}
 for scenario,records in d['scenarios'].items():
  opt=fit(records,roster,center);q0=np.zeros(7);q1=np.array(opt['parameters']);models={}
  for mode,q in [('prior',q0),('feature',q1)]:
   xyz=reconstruct(records,roster,center,q);feat=marker_score(records,roster,center,q,xyz,'val');sil=outline_score(masks,roster,center,q,'val');models[mode]=dict(q=q.tolist(),correction=camera(nom,q)[1].tolist(),landmarks=xyz,markerVal=feat,outlineVal=sil)
  a,b=models['prior'],models['feature'];f0=a['markerVal'];f1=b['markerVal'];s0=a['outlineVal'];s1=b['outlineVal']
  # Original Q1/e1 gates preserved exactly.
  gates=dict(checkMean=f1['check']['mean']<=f0['check']['mean']-.05,checkMedian=f1['check']['median']<=f0['check']['median']-.05,cameraMean=f1['camera']['mean']<=f0['camera']['mean']+.10,outlineAll=s1['metrics']['all']['mean']<=s0['metrics']['all']['mean']+.15,outlineRegions=all(s1['metrics'][k]['mean']<=s0['metrics'][k]['mean']+.35 for k in ['upper','middle','lower']),noAdditionalEmptyRows=set(s1['emptyRows']).issubset(set(s0['emptyRows'])))
  old=bool(all(gates.values()));sens=[];valid=True
  for group in range(4):
   rr=[x for x in records if not(x['region']==group and x['role']=='camera')]
   try:
    z=fit(rr,roster,center);c=camera(nom,np.asarray(z['parameters']))[1];di=float(np.max(np.abs(c-np.asarray(b['correction']))));sens.append(dict(omittedSector=group,success=bool(z['success']),knot=z['parameters'],maxAbsYawDifference=di,regionCounts=z['regionCameraCounts']));valid &= bool(z['success']) and len(z['regionCameraCounts'])>=3
   except (AssertionError,ValueError,KeyError,np.linalg.LinAlgError)as err:
    sens.append(dict(omittedSector=group,success=False,failure=str(err)));valid=False
  mx=max([i['maxAbsYawDifference']for i in sens if 'maxAbsYawDifference'in i],default=None);sat=int((abs(q1)>=7.99).sum())
  risk=dict(sufficientMultiRegion=valid,maxLeaveSectorYawDifferenceDeg=mx,maxSensitivityGate=bool(valid and mx is not None and mx<=4.),knotBoundHits=sat,knotSaturationGate=sat<2)
  new=bool(old and valid and risk['maxSensitivityGate'] and risk['knotSaturationGate'])
  OUT[str(seed)][scenario]=dict(optimizer=opt,models=models,originalGates=gates,oldSelectFeature=old,extendedGates=risk,newSelectFeature=new,leaveSectorTrainOnly=sens)
  print(seed,scenario,'feature val check',round(f0['check']['mean'],3),round(f1['check']['mean'],3),'outline',round(s0['metrics']['all']['mean'],3),round(s1['metrics']['all']['mean'],3),'old/new',old,new,'mx/caps',mx,sat,flush=True)
report=dict(scope='All four geometry cases, 12 scenario decisions and every original/extended gate were computed from TRAIN/VALIDATION only; no test metric or truth file is read. Test files logically present but masked. Do not revise decisions after evaluation.',preRegisterSHA=source['preregisterSHA'],sourceFreezeSHA=hashlib.sha256((D/'source-freeze.json').read_bytes()).hexdigest(),solverSHA=source['solverSHA'],cases=OUT)
(D/'frozen-all-validation-decisions.json').write_text(json.dumps(report,separators=(',',':')));print('decision freeze SHA',hashlib.sha256((D/'frozen-all-validation-decisions.json').read_bytes()).hexdigest(),flush=True)
