"""Local same-camera dark-mask diagnostic on original observed frontal views.
Actual source threshold has limited specificity; not a full-face score.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
p=argparse.ArgumentParser(description=__doc__);p.add_argument('cameras',type=Path);p.add_argument('before',type=Path);p.add_argument('after',type=Path);a=p.parse_args();base=a.before;after=a.after;C=json.loads(a.cameras.read_text())
rows=[]
def dark(path):
 q=np.asarray(Image.open(path).convert('RGB')).astype(int);r,g,b=q.transpose(2,0,1)
 return (q.max(2)<155)&(q.min(2)>18)&(r-g<36)&(b-g>-17)
for v in C['fit']+C['holdout']:
 n=v['frame'];R,A,B=[dark(p)[175:295,100:420] for p in [base/f'raw-{n}.png',base/f'model-{n}.png',after/f'model-{n}.png']]
 m=A!=B;err0=R!=A;err1=R!=B;rows.append(dict(frame=n,yaw=v['yaw_deg'],split=v['split'],before=int(err0.sum()),after=int(err1.sum()),changed=int(m.sum()),changed_improved=int((m&err0&~err1).sum()),changed_worse=int((m&err1&~err0).sum())))
print(json.dumps(rows,indent=2));(after/'fringe-dark-diagnostic.json').write_text(json.dumps({'scope':'Actual fixed camera visible dark pixel diagnostic x100..419 y175..294; not manual segmentation, includes some black brows/lash and shadows; all nine reliable observed cameras, no fabricated reverse','records':rows},indent=2))
for split in ['fit','holdout']:
 q=[r for r in rows if r['split']==split];print(split,{k:sum(x[k] for x in q) for k in ['before','after','changed','changed_improved','changed_worse']})
W=180;H=185;sheet=Image.new('RGB',(4*W,3*H),'white')
for i,n in enumerate([0,18,36,42]):
 for j,ip in enumerate([base/f'raw-{n}.png',base/f'model-{n}.png',after/f'model-{n}.png']):
  im=Image.open(ip).convert('RGB').crop((100,90,420,410));im.thumbnail((W,H));sheet.paste(im,(i*W,j*H))
sheet.save(after/'front-source-previous-current-small.jpg',quality=78)
