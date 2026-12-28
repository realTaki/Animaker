"""Infer visible normals from actual gray PNGs and known calibration only."""
import numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
D=Path(__file__).parent;src=D/'train';meta=json.loads((src/'cameras.json').read_text())
L=np.array(meta['lights']);ambient=meta['ambient'];diffuse=meta['diffuse'];data={};recs=[]
for i in range(6):
 m=np.asarray(Image.open(src/f'mask-{i:02}.png'))==255;dist=distance_transform_edt(m);y,x=np.indices(m.shape);eligible=(dist>=2.)&(y%5==2)&(x%5==2)
 yy,xx=np.where(eligible);images=np.array([np.asarray(Image.open(src/f'light-{i:02}-{j:02}.png'))for j in range(9)]).astype(float)/255
 z=(images[:,yy,xx].T-ambient)/diffuse;ps=[];ns=[];res=[];reasons={}
 for (a,b),s in zip(zip(xx,yy),z):
  on=s>.035
  if int(on.sum())<3 or np.linalg.matrix_rank(L[on])!=3:status='rank'
  elif np.linalg.cond(L[on])>15:status='condition'
  else:
   n=np.linalg.lstsq(L[on],s[on],rcond=None)[0];length=np.linalg.norm(n);pred=np.maximum(L@n,0);r=np.sqrt(np.mean((pred-s.clip(0,None))**2))
   if not (.94<=length<=1.06):status='length'
   elif r>.012:status='residual'
   elif n[2]<-.005:status='orientation'
   else:
    ps.append([a+.5,b+.5]);ns.append(n/length);res.append(float(r));continue
  reasons[status]=reasons.get(status,0)+1
 data[f'xy{i}']=np.array(ps,float).reshape(-1,2);data[f'n{i}']=np.array(ns,float).reshape(-1,3);recs.append(dict(view=i,eligible=len(xx),retained=len(ps),coverage=len(ps)/len(xx)if len(xx)else 0,meanIntensityRMS=float(np.mean(res))if res else None,rejected=reasons))
gate=all(r['retained']>=30 and r['coverage']>=.7 for r in recs)
np.savez_compressed(D/'candidate/image-cues.npz',**data);(D/'candidate/cue-report.json').write_text(json.dumps(dict(records=recs,passed=gate,scope='derived solely from 8-bit image intensity; no true source normal validation or hidden data'),indent=1));print(json.dumps(recs,indent=1));print('cue gate',gate)
