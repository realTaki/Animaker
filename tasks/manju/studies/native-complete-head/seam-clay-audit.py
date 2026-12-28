"""Lighting-specific actual same-camera visible seam gradient diagnostic.
Measure same original physical rim projected to true common clay screenshots,
no comparison of source photometric appearance and no fit."""
from pathlib import Path
import numpy as np,json
from PIL import Image
D=Path(__file__).resolve().parent
P=np.load(D.parent/'front.npz')['P'];C=json.loads((D.parent.parent/'registered-cameras.json').read_text())['frames'];M=25;r={}
for f,j in [('86',2),('176',5)]:
 o=C[f];a=np.deg2rad(o['yaw']);side=P[1+M-1:-1:M]if o['yaw']>0 else P[1:-1:M];u=o['centerX']+264*(side[:,0]*np.cos(a)-side[:,2]*np.sin(a));v=180-264*(side[:,1]-o['centerY']);ii=np.argsort(v);v,u=v[ii],u[ii]
 Y=np.arange(round(o['crownTopRow']+(1-.9)*264),round(o['crownTopRow']+(1-.55)*264),2);X=np.interp(Y,v,u);r[f]={}
 for name,p in [('v1',D/'native-complete-actual.png'),('rear3',D/'rear3/native-complete-actual.png')]:
  im=np.asarray(Image.open(p).convert('RGB').crop((j*310,360,(j+1)*310,720))).astype(float);g=im@np.array([.2126,.7152,.0722]);val=[]
  for y,x in zip(Y,X):
   z=round(x);val.append(np.abs(np.diff(g[y,z-3:z+4])).max())
  r[f][name]={'samples':len(val),'medianMaxAdjacentLumaDeltaWithin3px':float(np.median(val)),'p95MaxAdjacentLumaDeltaWithin3px':float(np.percentile(val,95))}
(D/'rear3/seam-clay-diagnostic.json').write_text(json.dumps({'scope':'Matched actual common clay, fixed identical original visible side rim projected across y .55–.90H; local max neighbor luma difference in +/-3px strip at each registered scanline. Diagnostic lighting-specific only, not shape truth.','metrics':r},indent=2)+'\n')
