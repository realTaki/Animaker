"""No fit: read frozen predictions and true native labels after freeze."""
from pathlib import Path
import hashlib,json,numpy as np,sys
p=Path(sys.argv[1]if len(sys.argv)>1 else '.');f=p/'predicted/freeze.json';o=json.loads(f.read_text());t=json.loads((p/'held/eval-only/receipt.json').read_text());T={r['id']:r for r in t['rows']}
assert o['observations_sha256']==t['observation_receipt_sha256']
Z={}
for domain in ['all','held']:
 a=[r for r in o['rows'] if domain=='all'or T[r['id']]['kind'].startswith('held')];d={}
 for side in ['L','R']:
  rr=[r for r in a if not r['confidence'][side]['common_far_eye_abstain']];sd=np.asarray([r['confidence'][side]['glr_sigma_px']for r in rr]);raw=np.asarray([r['raw_mapper_blink'][side]for r in rr]);target=np.asarray([T[r['id']][side]for r in rr]);op=target==0;sh=target==1
  d[side]={'geometrically_eligible':len(rr),'accepted_gnm':sum(not r['confidence'][side]['gnm_abstain'] for r in rr),'sigma_px_min_median_max':[float(sd.min()),float(np.median(sd)),float(sd.max())],'raw_mapper_min_median_max':[float(raw.min()),float(np.median(raw)),float(raw.max())],'raw_mapper_native_open_mean':float(raw[op].mean()),'raw_mapper_native_full_closed_mean':float(raw[sh].mean()),'target_full_closed_count':int(sh.sum())}
 Z[domain]=d
z={'prediction_freeze_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'confidence_diagnostic':Z,'scope':'Descriptive unthresholded channel outputs from the already frozen estimator; not a new arm or rescue. No conclusion on full GMR or isolated official mapper beyond this GLR/ridge-input route.'}
(p/'evaluation/uncertainty-diagnostic.json').write_text(json.dumps(z,indent=2)+'\n');print(json.dumps(z,indent=2))
