import json,sys
from pathlib import Path
d=Path(sys.argv[1]);c=json.load(open(d/'config.json'));e=json.load(open(d/'held-extension.json'))
r=c['held']+e['addedHeld'];v={'center_m':c['center'],'span_m':c['span'],'pixels':[512,512]}
(d/'stock-protocol.json').write_text(json.dumps({'held_views':{'yaw_pitch_deg':r[:4],'closeup_yaw_pitch_deg':r[4:],'full':v,'closeup':v}},indent=2)+'\n')
