"""Fixed held native ordinary render roster, camera targets from source rest only."""
from pathlib import Path
from glb import SOURCE
import json
D=Path(__file__).parent;cfg=json.load(open(D/'config.json'));q=json.load(open(D/'qualification.json'));a={};cases=[]
for role,s in SOURCE.items():
  for arm in ('Source','A','B'):
    a[role+'-'+arm]=s['path']if arm=='Source'else str(D/'candidates'/f'{role}-{arm}.glb')
  r=cfg['roles'][role]
  for i,y,p in zip(cfg['renderHeldIndices'],cfg['renderYaws'],cfg['renderPitches']):
    cases.append({'id':f'h{i:02}','role':role,'clip':r['clip'],'time':q['roles'][role]['heldSubframeTimesSeconds'][i],'yaw':y,'pitch':p,'target':r['cameraTarget'],'span':r['span']})
(D/'render-config.json').write_text(json.dumps({'assets':a,'cases':cases,'fineResolution':cfg['fineResolution']},indent=2)+'\n')
