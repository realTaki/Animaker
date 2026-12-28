from pathlib import Path
import os,json,hashlib
import numpy as np
from PIL import Image,ImageDraw
D=Path(__file__).parent
R=Path(os.environ['E3_REPO'])
A=json.loads((D/'source-anchors.json').read_text());r={}
for role in ['pilot','willow']:
 p=R/f'tasks/{role}/inputs/views/body/full-body-four-view.png';orig=Image.open(p).convert('RGB');im=orig.resize(tuple(A[role]['imageSize']),Image.Resampling.LANCZOS);rgb=np.asarray(im).astype(float);proof=im.copy();dr=ImageDraw.Draw(proof);rows=[]
 for v in A[role]['views']:
  points=[]
  for y,x0 in v['points']:
   scores=[]
   for x in range(x0-12,x0+13):
    left=rgb[y-2:y+3,x-6:x-1].mean((0,1));right=rgb[y-2:y+3,x+2:x+7].mean((0,1))
    score=np.linalg.norm(left-right)
    if role=='pilot':
     # Cloth differs from gray source background: actual pale white or
     # lavender interior; do not force a mean brightness sign.
     pass
    if role=='willow':
     # Gray coat darker than cream background on known outside edge.
     sign=1 if v['edge']=='right' else -1
     if (right[0]-left[0])*sign<=0:score*=.25
    scores.append(score-.15*abs(x-x0))
   x=x0-12+int(np.argmax(scores))
   points.append({'y':y,'guideX':x0,'observedX':x,'contrast':float(max(scores)),'eligible':bool(max(scores)>=70 and abs(x-x0)<12)})
   dr.ellipse((x-3,y-3,x+3,y+3),fill='#ed2646')
  x=v['ankleX'];y=v['soleY'];dr.line((x-9,y,x+9,y),fill='#00d6b2',width=2);dr.line((x,y-9,x,y+2),fill='#00d6b2',width=2)
  rows.append({**v,'points':points})
 proof.save(D/f'{role}-source-edges.jpg',quality=93)
 r[role]={'sourceSHA':hashlib.sha256(p.read_bytes()).hexdigest(),'figureHeightPx':A[role]['frontSoleY']-A[role]['frontCrownY'],'imageSize':A[role]['imageSize'],'views':rows}
(D/'source-observations.json').write_text(json.dumps(r,indent=2)+'\n')
for role in r:
 print(role, [[(q['y'],q['guideX'],q['observedX'],round(q['contrast'])) for q in v['points']] for v in r[role]['views']])
