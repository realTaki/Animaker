"""Historical source-calibration regression: previously frozen shape-only frames,
not independently novel or blind, no fit. Actual native P/I mask at original gauge."""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster
T=time.monotonic();s=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));a=np.load(s);pre=json.load(open(s.parent/'preflight.json'));g=pre['global_alignment'];axis=g['axis']+g['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];W,H=320,380;target=[0,1.45,0];span=.38;mag=H/span/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-target[1])*H/span-top*mag]]);chin=int(round(H/2-(1.61064-.273-target[1])*H/span))
models={k:PosedGLB(p)for k,p in {'prior':__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'),'V4':D/'candidate-v4.glb','V5':D/'candidate-v5.glb'}.items()}
geometry={k:[p for p in m.parts()if not p.name.startswith(('hair.','new-hair.'))]for k,m in models.items()};geometry={k:(*join(v),[p.two_sided for p in v])for k,v in geometry.items()}
def met(a,b):
 A=a^binary_erosion(a);B=b^binary_erosion(b);return dict(iou=float((a&b).sum()/(a|b).sum()),meanSymmetricContourPx=float(.5*(distance_transform_edt(~A)[B].mean()+distance_transform_edt(~B)[A].mean())))
rows=[]
for f in pre['frame_split']['shape_only_held']:
 i=int(np.flatnonzero(a['frames']==f)[0]);yaw=float(a['yaw'][f]);sm=cv2.warpAffine(a['mask'][i].astype('uint8'),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool)[:chin];r={'frame':f,'yawApprox':yaw}
 for k,(P,F,o,ts)in geometry.items():
  camera=Camera(target,span,yaw,0,(H,W));fg=raster(camera(P),F,(H,W),np.array([not t for t in ts])[o])[0]>=0;r[k]=met(sm,fg[:chin])
 rows.append(r)
res={'scope':'Historical source shape-only split (already used for previous project development), not new blind evaluation. Approximate source camera; source mask and candidate native geometry fixed, above common chin crop, all 13 fixed source frames. No fit.','sourceAcquisitionSHA256':hashlib.sha256(s.read_bytes()).hexdigest(),'rows':rows,'mean':{k:{n:float(np.mean([r[k][n]for r in rows]))for n in ('iou','meanSymmetricContourPx')}for k in models},'seconds':time.monotonic()-T}
(D/'final-bare-historical-regression.json').write_text(json.dumps(res,indent=2)+'\n');print(res['mean'],res['seconds'])
