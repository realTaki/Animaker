"""Small diagnostic of actual anterior dark hair boundary in reliable
side/oblique source cameras. At these yaw/row ranges the left edge is
the crown/fringe, not a lower-face or isolated lash point. These are
visible pixel masks, not ground-truth segmented geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('cams',type=Path);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
D=json.loads(a.cams.read_text())
def edge(path):
 im=np.asarray(Image.open(path).convert('RGB')).astype(int);r,g,b=im.transpose(2,0,1);m=(im.max(2)<155)&(im.min(2)>18)&(r-g<36)&(b-g>-17)
 o={}
 for y in range(190,280,5):
  q=np.flatnonzero(m[y,85:300])+85
  runs=np.split(q,np.flatnonzero(np.diff(q)>1)+1)
  v=next((x for x in runs if len(x)>=4),None)
  if v is not None:o[y]=int(v[0])
 return o
rows=[]
for v in D['fit']+D['holdout']:
 if not 49<=v['yaw_deg']<=95:continue
 n=v['frame'];R,O,N=[edge(p) for p in [a.before/f'raw-{n}.png',a.before/f'model-{n}.png',a.after/f'model-{n}.png']]
 for y in sorted(set(R)&set(O)&set(N)):
  rows.append({'frame':n,'split':v['split'],'yaw':v['yaw_deg'],'crop_y':y,'source':R[y],'before':O[y],'after':N[y],'before_abs':abs(R[y]-O[y]),'after_abs':abs(R[y]-N[y])})
summary={}
for split in ['fit','holdout']:
 q=[r for r in rows if r['split']==split]
 summary[split]={'n_rows':len(q),'frames':sorted(set(r['frame'] for r in q)),'before_mae_px':float(np.mean([r['before_abs'] for r in q])) if q else None,'after_mae_px':float(np.mean([r['after_abs'] for r in q])) if q else None}
a.out.write_text(json.dumps({'definition':'520 crop actual pixels, y190..275, 49–95 degrees calibrated only, row leftmost connected run >=4 dark pixels, no source reverse inferred.','rows':rows,'summary':summary},indent=2));print(json.dumps(summary,indent=2))
