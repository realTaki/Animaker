"""Measure observed silhouette edges from actual calibrated WebGL PNGs, as
opposed to the analytic fitting objective. Same raw row/visibility protocol.
"""
import argparse,json,subprocess as sp,io
from pathlib import Path
from PIL import Image
import numpy as np
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('renders',type=Path);a=p.parse_args()
views=[(0,0),(42,-40),(63,-78),(78,83),(138,180),(30,-24),(48,-53),(90,99)]
levels=np.linspace(.055,.955,32)
def edges(ar,y):
 rs=[]
 for yy in range(y-1,y+2):
  if not 0<=yy<len(ar):continue
  q=ar[yy];bg=np.median(np.r_[q[:22],q[-22:]].reshape(-1,3),axis=0);xs=np.flatnonzero((np.linalg.norm(q-bg,axis=1)>25)|(q.max(axis=1)<135))
  if len(xs)>12:rs.append([xs.min(),xs.max()])
 return np.median(rs,axis=0) if rs else None
out=[]
for n,yaw in views:
 raw=np.asarray(Image.open(io.BytesIO(sp.check_output(['ffmpeg','-v','error','-i',str(a.video),'-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-']))).convert('RGB')).astype(float)
 imgs={m:np.asarray(Image.open(a.renders/f'{m}-{n}.png').convert('RGB')).astype(float) for m in ['seed','cage']};err={m:[] for m in imgs}
 for f in levels:
  y=round(124+528*f);v=(388-y)/528;s=edges(raw,y)
  if s is None:continue
  if abs(yaw)<15 or abs(yaw)>155: use=[f<.60 or .865<f<.94]*2
  elif abs(yaw)<67: use=[True,True] if f<.61 else ([False,f<.96] if yaw<0 else [f<.96,False])
  else:use=[f<.845,f<.965] if yaw<0 else [f<.965,f<.845]
  for m,im in imgs.items():
   S=im.shape[0];r=edges(im,round((.5-v/1.30)*S))
   if r is not None:
    for i in range(2):
     if use[i]:err[m].append(abs((r[i]/S-.5)*1.30-(s[i]-360)/528))
 out.append({'frame':n,**{m:{'n':len(e),'mae_H':float(np.mean(e)),'max_H':float(np.max(e))} for m,e in err.items()}})
print(json.dumps(out,indent=2))
