"""Diagnostic dark outer hair boundary immediately behind the near ear.
Calibrated observed source cameras only. Dark pixel segmentation and a
right-contiguous run are weak visual measurements, not true 3D ground truth.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('cameras',type=Path);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
D=json.loads(a.cameras.read_text())
def edge(path):
 ref=np.asarray(Image.open(path).convert('RGB')).astype(int);r,g,b=ref.transpose(2,0,1);m=(ref.max(2)<155)&(ref.min(2)>18)&(r-g<36)&(b-g>-17)
 out={}
 for y in range(300,401,10):
  q=np.flatnonzero(m[y,200:445])+200
  split=np.split(q,np.flatnonzero(np.diff(q)>1)+1)
  # Require a genuine sizeable dark run which reaches the far side
  # behind the near ear, rather than a foreground whisker or isolated pixel.
  near=[s for s in split if len(s)>=6 and s[-1]>=414]
  if near:out[y]=int(near[-1][0])
 return out
rows=[]
for v in D['fit']+D['holdout']:
 if not 28<=v['yaw_deg']<=95:continue
 n=v['frame'];R,O,N=[edge(p) for p in [a.before/f'raw-{n}.png',a.before/f'model-{n}.png',a.after/f'model-{n}.png']]
 for y in sorted(set(R)|set(O)|set(N)):
  rows.append(dict(frame=n,split=v['split'],yaw=v['yaw_deg'],crop_y=y,source=R.get(y),before=O.get(y),after=N.get(y)))
summary={}
for split in ['fit','holdout']:
 selected=[r for r in rows if r['split']==split]
 q=[r for r in selected if all(r[k] is not None for k in ['source','before','after'])]
 summary[split]=dict(expected_rows=len(selected),matched_rows=len(q),frames=sorted(set(r['frame'] for r in q)),before_mae_px=float(np.mean([abs(r['source']-r['before']) for r in q])) if q else None,after_mae_px=float(np.mean([abs(r['source']-r['after']) for r in q])) if q else None)
a.out.write_text(json.dumps(dict(definition='520 crop, y300..400 inclusive, 28..95° calibrated observations only; rightmost >=6-pixel dark run reaching x>=414, missing rows exposed; not a whole contour or pixel IoU metric',rows=rows,summary=summary),indent=2));print(json.dumps(summary,indent=2))
