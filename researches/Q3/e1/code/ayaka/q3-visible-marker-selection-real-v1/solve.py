import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent/'q3-adaptive-camera-real-v1'))
from fit import fit
D=Path(__file__).parent
for arm in ['A','B']:
 data=json.loads((D/f'train/{arm}-observations.json').read_text());q=fit(data);(D/f'candidate/{arm}.json').write_text(json.dumps(q,indent=1,allow_nan=False));print(arm,'accepted',len(q['accepted']),'/',len(q['markerRoster']))
