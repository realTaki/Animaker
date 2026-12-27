"""Private candidate only: one fitted plane's front-depth parameter +1mm.
No change to other piece or topology. No fitting against edit target.
"""
from pathlib import Path
import json,struct,hashlib
import numpy as np
D=Path(__file__).parent
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
def read(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);buf=b[28+n:]
 def get(i,d,cols):
  m=j['accessors'][i];v=j['bufferViews'][m['bufferView']];return np.frombuffer(buf,dtype=d,count=m['count']*cols,offset=v.get('byteOffset',0)+m.get('byteOffset',0)).reshape(-1,cols).copy()
 return get(0,'<f4',3),get(1,'<f4',3),get(2,'<u4',1).reshape(-1,3)
pr0,N0,T0=read(D/'optical-visible-plane-coarse-0.glb');pr1,N1,T1=read(D/'optical-visible-plane-coarse-1.glb')
p0=pr0.astype(float)*np.array([1,-1,1])*scale;t0=T0[:,[0,2,1]];p1=pr1.astype(float)*np.array([1,-1,1])*scale;t1=T1[:,[0,2,1]]
shift=p0.copy();shift[:,2]+=.001*scale
new,t,h=glb_roundtrip(D/'optical-plane-private-one-param-plus1mm.glb',shift,t0,scale)
P,N,T=read(D/'optical-plane-private-one-param-plus1mm.glb')
assert np.array_equal(T,T0)and np.array_equal(P[:,:2],pr0[:,:2])
assert np.max(abs((P[:,2].astype(float)-pr0[:,2].astype(float))-.001))<2e-8
rows=[]
for a in [0,-45,45]:
 def centroid(z):
  y,x=np.nonzero(np.isfinite(z));return np.array([x.mean(),y.mean()])if len(x)else np.array([np.nan,np.nan])
 z0=zrender(p0,t0,a,0);z1=zrender(new,t,a,0);c0=centroid(z0);c1=centroid(z1)
 rows.append({'yaw':a,'actualCentroidDeltaPx':(c1-c0).tolist(),'predictedSubpixelXDeltaPx':float(-.001*scale*np.sin(np.deg2rad(a)))})
out={'scope':'One candidate plane intercept edited +1mm along fixed original front-depth axis, no refit, no GT recoverability claim. Other separate actual candidate file unchanged. Private only.','oldPartSHA':sha(D/'optical-visible-plane-coarse-0.glb'),'newEditedPartSHA':h,'otherPartSHA':sha(D/'optical-visible-plane-coarse-1.glb'),'editedVertices':len(P),'exactXY':bool(np.array_equal(P[:,:2],pr0[:,:2])),'exactTopology':bool(np.array_equal(T,T0)),'maxZTranslationErrorM':float(np.max(abs(P[:,2].astype(float)-pr0[:,2].astype(float)-.001))),'maxNormalDelta':float(np.max(abs(N-N0))),'projectedEvidence':rows}
path=D/'optical-plane-param-edit-receipt.json';path.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2))
