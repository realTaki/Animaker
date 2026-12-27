"""Read actual standard-loader role ID renders; measure visible source fringe
using a fixed 2D registration. The manual observation file contains only
numeric coordinates. This is not camera calibration or a claim of likeness.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
if len(sys.argv)!=9:raise SystemExit('Usage: measure-crown-boundary.py old.glb new.glb old-ID.png old-receipt.json new-ID.png new-receipt.json source-profile.json destination.json')
old,new,oldpng,oldreceipt,newpng,newreceipt,source,out=map(Path,sys.argv[1:])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(asset,png,r):
 q=json.loads(r.read_text());assert q['assetSHA']==digest(asset) and q['pngSHA']==digest(png)
 rgb=next(tuple(map(int,c.split(',')))for c,v in q['map'].items()if v=='Explicit low polygon head')
 im=np.asarray(Image.open(png).convert('RGBA'));assert im.shape==(900,900,4)
 hit=(im[:,:,:3]==rgb).all(2)
 result={}
 for x in range(265,646,2):
  y=np.flatnonzero(hit[210:520,x])
  if len(y):result[x]=int(210+y[0])
 return result
d=json.loads(source.read_text());s=np.array(d['eyeCenters_Source']);r=np.array(d['eyeCenters_GLB']);scale=(r[1,0]-r[0,0])/(s[1,0]-s[0,0])
S=(np.asarray(d['sourceTrace'])-s.mean(0))*scale+r.mean(0);assert len(S)>20 and np.isfinite(S).all() and all(np.diff(S[:,0])>0)
A,B=read(old,oldpng,oldreceipt),read(new,newpng,newreceipt);xx=sorted(A.keys()&B.keys());assert len(xx)>20
y=np.interp(xx,S[:,0],S[:,1]);scores=[float(np.mean(np.abs(y-np.array([v[x]for x in xx]))))for v in [A,B]]
k=int(np.argmin(y));report={'observed':d['sourceFrameSeconds'],'registration':'Approximate horizontal eye center 2D registration. Actual GLTFLoader skin-ID upper boundary; common columns only; not camera calibration.','sampleCount':len(xx),'widthCommonPx':[xx[0],xx[-1]],'meanAbsolutePx':scores,'notchY':[float(y[k]),A[xx[k]],B[xx[k]]],'assetSHA':[digest(old),digest(new)],'idImageSHA':[digest(oldpng),digest(newpng)]}
out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
