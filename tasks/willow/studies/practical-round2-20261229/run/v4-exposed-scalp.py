"""Actual V3 visible scalp witness positions in same physical gauge, sampled from
stock geometry via canonical native raster. It is a support diagnostic, not
source target hair geometry."""
import sys,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent.parent;R=D/'frozen-kit';sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera,raster,join
m=PosedGLB(D/'run/willow-r2-v3.glb');P,F,owner=join(list(m.parts()));parts=list(m.parts());hi=next(i for i,p in enumerate(parts)if p.name=='head/0')
all=[];summary=[]
for yaw in range(0,360,45):
 cam=Camera([0,1.45,0],.76,yaw,0,size=(360,288));xyz=cam(P);hit,w,near=raster(xyz,F,cam.size,np.array([not p.two_sided for p in parts])[owner])
 ids=np.where((hit>=0)&(owner[np.maximum(hit,0)]==hi));ix=hit[ids];q=(P[F[ix]]*w[ids][:,:,None]).sum(1);q=q[q[:,1]>=1.63]
 if len(q):all.extend(q.tolist());summary.append(dict(yaw=yaw,count=len(q),min=q.min(0).tolist(),max=q.max(0).tolist(),mean=q.mean(0).tolist()))
all=np.array(all);theta=np.degrees(np.arctan2(all[:,0],all[:,2]));bins=[]
for a in np.arange(-180,180,15):
 q=all[(theta>=a)&(theta<a+15)]
 if len(q):bins.append(dict(theta=[int(a),int(a+15)],n=len(q),yMinMax=[float(q[:,1].min()),float(q[:,1].max())],mean=q.mean(0).tolist()))
out={'source':'V3 actual native visible upper scalp witness, duplicate views counted separately','views':summary,'angular_bins':bins}
(D/'run/v4-exposed-scalp.json').write_text(json.dumps(out,indent=2))
for v in summary:print(v['yaw'],v['count'],np.round(v['mean'],4))
for v in bins:
 if v['n']>40:print(v)
