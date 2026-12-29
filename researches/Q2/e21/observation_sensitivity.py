"""Read-only actual source forward-bank semantic measurement sensitivity. No new fit or image."""
from pathlib import Path
import json,hashlib,numpy as np
D=Path(__file__).resolve().parent;f=json.loads((D/'results/candidate-freeze.json').read_text());b=f['common21PhysicalBankActualMeasures'];neutral=next(q['measurementsPx']for q in b if q['family']is None);families=['contour','jaw','noseHeight','eyeWidth','eyeSeatHeight'];rows={}
for k in families:
 pos=next(q['measurementsPx']for q in b if q['family']==k and q['value']==1)
 neg=next(q['measurementsPx']for q in b if q['family']==k and q['value']==-1)
 a={}
 for n,v in neutral.items():
  if v is None or pos[n]is None or neg[n]is None:continue
  a[n]={'nativePlusChangePx':pos[n]-v,'nativeMinusChangePx':neg[n]-v,'signedSecantPxPerCoeff':(pos[n]-neg[n])/2}
 def top(prefix):
  rr=[(j,v)for j,v in a.items()if j.startswith(prefix)];rr.sort(key=lambda q:-abs(q[1]['signedSecantPxPerCoeff']));return [dict(measurement=n,**v)for n,v in rr[:4]]
 rows[k]={'actualHighestVisibleOutlineSensitivities':top('outline'),'actualHighestVisibleSemanticSensitivities':top('semantic'),'allObservedMeasures':a}
out={'nativeSourceFreezeSHA':hashlib.sha256((D/'results/candidate-freeze.json').read_bytes()).hexdigest(),'actualOriginalForwardBank':rows,'scope':'Existing exact original native source independent positive/negative endpoints in frozen 21 probe bank only. Signed secant ranges may be asymmetric; actual projected scalar sensitivity, not statistical accuracy or a universal landmark model.'}
(D/'results/actual-function-observation-sensitivity.json').write_text(json.dumps(out,indent=2))
for k,r in rows.items():
 print(k,'outline',r['actualHighestVisibleOutlineSensitivities'][:2],'local',r['actualHighestVisibleSemanticSensitivities'][:2])
