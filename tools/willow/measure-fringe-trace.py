"""Role contour study. Supply manually traced, visible source and actual
render hair/skin polylines from private reference images, each monotone in
x, plus two approximate eye-center anchors. This is 2D registration, not
source-camera or 3D reconstruction. The images are not repository content.
"""
import sys,json,math
from pathlib import Path
import numpy as np
d=json.loads(Path(sys.argv[1]).read_text())
def poly(key):
 a=np.asarray(d[key],float);assert a.ndim==2 and a.shape[1]==2 and len(a)>1 and np.isfinite(a).all()and (np.diff(a[:,0])>0).all(),key
 return a
S=poly('sourceTrace');A=poly('modelBaselineTrace');B=poly('modelR39cTrace')
s=np.asarray(d['eyeCenters_Source'],float);r=np.asarray(d['eyeCenters_GLB'],float)
assert s.shape==r.shape==(2,2)and np.isfinite(s).all()and np.isfinite(r).all()and s[1,0]>s[0,0]and r[1,0]>r[0,0]
# Frontal, approximately horizontal eye-center anchor pairs; explicitly
# retain same source and model scale/center for both candidate traces.
scale=(r[1,0]-r[0,0])/(s[1,0]-s[0,0]);ref=(S-s.mean(0))*scale+r.mean(0)
X=np.arange(max(ref[0,0],A[0,0],B[0,0]),min(ref[-1,0],A[-1,0],B[-1,0])+1,2);assert len(X)>20
iy=lambda p:np.interp(X,p[:,0],p[:,1]);y=iy(ref)
notch=ref[np.argmin(ref[:,1])];assert X[0]<=notch[0]<=X[-1]
print(json.dumps({'registeredCommonSamples':len(X),'meanAbsolutePx':[float(np.mean(abs(iy(A)-y))),float(np.mean(abs(iy(B)-y)))],'notchY':[float(notch[1]),float(np.interp(notch[0],A[:,0],A[:,1])),float(np.interp(notch[0],B[:,0],B[:,1]))]},indent=2))
