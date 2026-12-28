"""Augment only actually acquired old eight and new two; exact original point solver."""
from pathlib import Path
import sys,json,hashlib
D=Path(__file__).parent;PREV=D.parent/'q3-visible-marker-selection-real-v1'
sys.path.insert(0,str(PREV))
sys.path.append(str(PREV.parent/"q3-adaptive-camera-real-v1"))
from fit import fit
base=json.loads((PREV/'train/B-observations.json').read_text());dec=json.loads((D/'train/extra-view-decisions.json').read_text())
assert hashlib.sha256((PREV/'train/B-observations.json').read_bytes()).hexdigest()==dec['baseObservationSHA256']
for arm in ['G','T']:
 add=[json.loads((D/f'train/{arm}-obs-{i:02}.json').read_text())for i in [0,1]]
 assert [q['angle']for q in add]==dec[arm] and len(base['views'])==8
 data={**base,'views':base['views']+add};x=fit(data)
 (D/f'candidate/{arm}.json').write_text(json.dumps(x,indent=1,allow_nan=False));print(arm,'accepted',len(x['accepted']),'side',sum(m['marker'].startswith(('C2','C3'))for m in x['accepted']))
