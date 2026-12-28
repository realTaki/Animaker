"""Post-fit actual geometric cross-section and source row support, no rendering/refit.
Rows outside locked visible-source bounds labelled unknown, not scored."""
from pathlib import Path
import json,sys,hashlib,numpy as np
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D/'pinned/base/qa'))
from mesh_report import read_glb
pre=json.loads((D/'preflight.json').read_text());c=pre['global_alignment'];H=520;top=pre['crown_common_raw_crop_y'];a=np.load(D/'acquisition.npz');ids={int(v):i for i,v in enumerate(a['frames'])};masks=a['mask'];ys=a['yaw']
old=Path('/tmp/animake-pr14-13-review62.RApK3v/actual-manju-joined.glb')
arms={}
for k,path in [('joined-old',old),('marker-new',D/'marker-head-joined.glb')]:
 p,f=read_glb(path)['head/0'];p=p.astype(float)
 if k=='joined-old':p[:,1]-=p[:,1].max()
 arms[k]=(p*H,f)
rows=[]
for frame in (0,45,86,176,210):
 t=float(ys[frame]);rad=np.radians(t);ox=c['axis']+c['rigid_x_offset_px']*np.cos(rad)-c['surface_center_z_px']*np.sin(rad)
 m=masks[ids[frame]];s=np.sin(rad);faces=[s>.25,s<-.25]
 for frac in (.98,1.0,1.01,1.02,1.03,1.04,1.05,1.06,1.07):
  y=int(round(H*frac));z=y+.5;ms=np.flatnonzero(m[top+y]);r={'frame':frame,'yaw':t,'yH':frac,'sourceImageRow':int(top+y),'sourceOuterEdgesPx':[int(ms.min()),int(ms.max())+1] if len(ms) else None,'face_side':[bool(f)for f in faces],'observable_edges_after_chin':[bool(z>pre['neck_limits_head_relative']['chin'] and z<pre['neck_limits_head_relative']['front' if ft else 'back']) for ft in faces]}
  for k,(p,f) in arms.items():
   x=ox+p[:,0]*np.cos(rad)-p[:,2]*np.sin(rad);down=-p[:,1]
   t0=np.ravel(f);t1=np.roll(f,-1,1).ravel();q=(np.minimum(down[t0],down[t1])<=z)&(np.maximum(down[t0],down[t1])>z)
   l,m1=t0[q],t1[q];k0=(z-down[l])/(down[m1]-down[l]);xx=x[l]+k0*(x[m1]-x[l]);r[k]=[float(xx.min()),float(xx.max())] if len(xx) else None
  rows.append(r)
(D/'actual-throat-support.json').write_text(json.dumps({'scope':'Actual section of raw standard GLB edges, exact same measured-camera registration; after-chin observation limits inherited from prereg; rows outside may include jaw/garment and are not claimed neck truth. Source extrema are view-dependent support, not corresponding landmarks. Diagnostic only, no fitting.','rows':rows},indent=2)+'\n')
for r in rows:
 if r['frame']==0 or r['frame']==86:
  print(r['frame'],r['yH'],r['sourceOuterEdgesPx'],r['joined-old'],r['marker-new'],r['observable_edges_after_chin'])
