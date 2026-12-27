"""Actual dark rear-hair boundary of original and real render crops.
Measured for the observed same side where it is separated from the face.
The opposite/rear camera estimates have no reliable source landmarks and
are not scored. Forehead skin mask is a different, weaker local diagnostic."""
import argparse,json
from pathlib import Path
from PIL import Image
import numpy as np
p=argparse.ArgumentParser();p.add_argument('camera',type=Path);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
D=json.loads(a.camera.read_text());rows=[]
def right_edge(d,k,n):
 a=np.asarray(Image.open(d/f'{k}-{n}.png').convert('RGB')).astype(int);m=(a.max(2)<130)&(a.min(2)>18)&(a[:,:,2]-a[:,:,0]>-5)
 return [int(q.max()) if len(q:=np.flatnonzero(m[y])) else None for y in range(130,451,10)]
for g in ['fit','holdout']:
 for v in D[g]:
  if v['yaw_deg']<20:continue
  n=v['frame'];obs=right_edge(a.before,'raw',n);old=right_edge(a.before,'model',n);new=right_edge(a.after,'model',n)
  for y,ref,b,c in zip(range(130,451,10),obs,old,new):
   if None not in [ref,b,c]:rows.append({'split':g,'frame':n,'y_crop_px':y,'source':ref,'before':b,'after':c,'before_abs_px':abs(ref-b),'after_abs_px':abs(ref-c)})
out={}
for g in ['fit','holdout']:
 z=[r for r in rows if r['split']==g];out[g]={'n_rows':len(z),'n_frames':len(set(r['frame'] for r in z)),'before_MAE_px':float(np.mean([r['before_abs_px'] for r in z])),'after_MAE_px':float(np.mean([r['after_abs_px'] for r in z]))}
a.out.write_text(json.dumps({'rows':rows,'summary':out,'definition':'dark right-edge mask, calibrated same side only, crop pixels not full source pixels, 130..450 rows at fixed stride10. Background/shoulder can affect the low edge; no pixel warp.'},indent=2));print(json.dumps(out,indent=2))
