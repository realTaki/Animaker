"""3D point triangulation from persistent observed pixels and calibrated image rows only."""
from pathlib import Path
import time,json
import numpy as np
from photometry import SIZE,SC
D=Path(__file__).parent
def fit(data):
 t=time.perf_counter();trace=[];accepted=[]
 for name in data['markers']:
  used=[v for v in data['views']if name in v['marks']]
  rec={'marker':name,'observedViews':[v['view']for v in used]}
  if len(used)<3:trace.append({**rec,'status':'insufficient-views'});continue
  W=np.concatenate([np.asarray(v['camera'])[:2] for v in used],axis=0)
  q=np.concatenate([(np.array(v['marks'][name])+.5-SIZE/2)*[1/SC,-1/SC] for v in used])
  pos=np.linalg.lstsq(W,q,rcond=None)[0];rank=int(np.linalg.matrix_rank(W));cond=float(np.linalg.cond(W));err=(W@pos-q)*SC
  rms=float(np.sqrt(np.mean(err**2)));maxerr=float(np.max(np.abs(err)))
  ok=rank==3 and cond<=5 and rms<=1. and maxerr<=1.5
  trace.append({**rec,'status':'accepted'if ok else 'unreliable','rank':rank,'condition':cond,'rmsPxCoordinate':rms,'maxResidualPxCoordinate':maxerr})
  if ok:accepted.append({'marker':name,'xyz':pos.tolist(),'observedViews':rec['observedViews']})
 return {'markerRoster':data['markers'],'trace':trace,'accepted':accepted,'runtimeSeconds':time.perf_counter()-t}
if __name__=='__main__':
 for arm in ['H','E']:
  data=json.loads((D/f'train/{arm}-observations.json').read_text());assert data['size']==SIZE and data['scale']==SC and len(data['views'])==8
  q=fit(data);(D/f'candidate/{arm}.json').write_text(json.dumps(q,indent=1,allow_nan=False));print(arm,len(q['accepted']),len(q['markerRoster']),q['runtimeSeconds'],flush=True)
