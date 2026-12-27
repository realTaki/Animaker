"""Small constrained slide-relax experiment on the actual L2 skin.
Lock semantic landmarks and observed silhouette support slots. Then use the
generic surface relaxation with exact anatomical model geometry, not images.
"""
import argparse,json,base64,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('mesh',type=Path);p.add_argument('coarse',type=Path);p.add_argument('cam',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'base'/'fitting'))
from multiview import *
from tangent_relax import *
V,F=load_obj(a.mesh);F=np.asarray(F);coarse=json.loads(a.coarse.read_text());cam=json.loads(a.cam.read_text());pose=cam.get('common_pose',cam.get('common_pose_fitted'))
views=cam.get('fit',cam.get('cage_fit'))+cam.get('holdout',cam.get('cage_holdout'));E=unique_edges(F);pos=physical_pose(V,pose)
# The original coarse vertex indices survive subdivision, so these are
# exact semantic anchor slots, not hand-waved screen-space paint points.
lock=np.zeros(len(V),bool)
for name in ['neck-base','neck-root','underchin','mandible','head-junction']:
 lock[coarse['semanticRings'][name]]=True
x,y,z=V.T
lock|=((abs(x)<.075)&(y>.14)&(y<.34)&(z>.27)) # lip/nose detail
lock|=((abs(x)>.06)&(abs(x)<.33)&(y>.275)&(y<.45)&(z>.24)) # orbital shell
lock|=((abs(x)>.27)&(y>.17)&(y<.44)) # pinna attachment
lock|=(y>.985) # crown apex
# Lock actual supporting mesh edges at many calibrated projected rows, not
# vertices chosen by moving a camera during rendering. This is an offline
# invariant on a single set of coordinates.
ys=np.linspace(-.20,.46,27)
for v in views:
 q=project(pos,v['yaw_deg'],v['offset']);B=q[E];A,B=B[:,0],B[:,1];d=B[:,1]-A[:,1]
 for yy in ys:
  t=(yy-A[:,1])/np.where(abs(d)>1e-9,d,1e-9);ok=(t>=0)&(t<=1)&(abs(d)>1e-9);ids=np.flatnonzero(ok)
  if not len(ids):continue
  xx=A[ids,0]+t[ids]*(B[ids,0]-A[ids,0]);lock[E[ids[np.argmin(xx)]]]=True;lock[E[ids[np.argmax(xx)]]]=True
L,locked,stats=tangent_relax(V,F,lock,iterations=2,step=.32)
q0=physical_pose(V,pose);q1=physical_pose(L,pose);diff=[]
for v in views:
 X=edge_extent(project(q0,v['yaw_deg'],v['offset']),E,ys);Y=edge_extent(project(q1,v['yaw_deg'],v['offset']),E,ys);valid=np.isfinite(X)&np.isfinite(Y)
 diff.extend(abs(X[valid]-Y[valid]))
stats.update({'contour_delta_mean_H':float(np.mean(diff)),'contour_delta_max_H':float(np.max(diff)),'camera_count':len(views),'movable_vertices':int((~locked).sum())})
(a.out/'relax-report.json').write_text(json.dumps(stats,indent=2))
(a.out/'relaxed.f32').write_bytes(L.astype('<f4').tobytes())
(a.out/'relaxed-position.mjs').write_text('// Explicit surface-tangent relaxation test, fixed XYZ data.\nexport const RELAXED_POSITIONS='+json.dumps(base64.b64encode(L.astype('<f4').tobytes()).decode())+';\n')
print(json.dumps(stats,indent=2))
