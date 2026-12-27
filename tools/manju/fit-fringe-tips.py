"""Approximate source-visible tip fitting under separately frozen cameras.
Only fixed world/anatomical points are fit; targets are uncertain 2D visual
landmarks, not guaranteed correspondences. Report held-out tips independently.
Use actual generated ribbon endpoints for real after-fit evaluation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('camera',type=Path);p.add_argument('before',type=Path);p.add_argument('out',type=Path);p.add_argument('--after',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/fitting'))
from multiview import project,physical_pose
O=json.loads((root/'reference/manju/fringe-observations.json').read_text())
D=json.loads(a.camera.read_text());V={str(v['frame']):v for v in D['fit']+D['holdout']};G={q['name']:q for q in json.loads(a.before.read_text())};A={q['name']:q for q in json.loads(a.after.read_text())} if a.after else {}
fit=set(map(str,O['fitFrames']));held=set(map(str,O['heldFrames']));assert fit.isdisjoint(held);assert fit=={str(v['frame']) for v in D['fit']};assert held=={str(v['frame']) for v in D['holdout']}
def pp(x,i):
 v=V[i];q=project(physical_pose(np.array([x]),D['common_pose']),v['yaw_deg'],v['offset'])[0]
 return np.array([(.825+q[0])/1.65*520,(.825-q[1])/1.65*520])
records=[]
for name,obs in O['tips'].items():
 old=np.array(G[name]['tip']);end=np.array(A[name]['tip']) if a.after else None
 result=least_squares(lambda q:np.r_[*[pp(q,i)-b for i,b in obs.items() if i in fit],.06*520*(q-old)],old,loss='soft_l1',f_scale=8)
 r={'name':name,'old_H':old.tolist(),'fitted_H':result.x.tolist(),'delta_H':(result.x-old).tolist(),'actual_after_H':end.tolist() if end is not None else None,'observations':[]}
 for i,b in obs.items():
  r['observations'].append({'frame':int(i),'split':'fit' if i in fit else 'held','source_approx_px':b,'before_px':float(np.linalg.norm(pp(old,i)-b)),'fitted_proxy_px':float(np.linalg.norm(pp(result.x,i)-b)),'actual_end_after_px':float(np.linalg.norm(pp(end,i)-b)) if end is not None else None})
 records.append(r)
out={}
for split in ['fit','held']:
 z=[q for r in records for q in r['observations'] if q['split']==split];out[split]={'n':len(z)}
 for k in ['before_px','fitted_proxy_px','actual_end_after_px']:
  if z and z[0][k] is not None:out[split][k]=float(np.mean([q[k] for q in z]))
a.out.write_text(json.dumps({'records':records,'summary':out},indent=2));print(json.dumps(out,indent=2))
