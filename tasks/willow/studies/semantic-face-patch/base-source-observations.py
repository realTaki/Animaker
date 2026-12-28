"""Willow historical visible source-camera consistency / silhouette support.
Manual visible eye corner and lip tracks only. Approximate rigid orthographic
camera estimated separately from any modeled head. No hidden source data,
no assumption that AI video frames are exact rotations. Historical frames
are regression observations, not blind heldout.
"""
from pathlib import Path
import os
from PIL import Image
import json, numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import binary_fill_holes,binary_closing,label
D=Path(os.environ['ANIMAKE_WILLOW_STUDY_DIR']) if 'ANIMAKE_WILLOW_STUDY_DIR' in os.environ else Path(__file__).resolve().parents[4]/'dist/face-semantic-study'
# Anatomical correspondences approximated manually from actual source crops.
# Eye corners are visible aperture junctions, not lash-tip extremities. Sign
# is physical viewer-left/right in original front. Far/occluded points omitted.
F0={'LI':(112,182),'RI':(168,182),'LO':(63,182),'RO':(217,182),'LM':(127,245),'RM':(153,245)}
obs={
 0:F0,
 50:{'RI':(92,180),'RO':(138,183),'LI':(57,181),'LO':(43,181),'LM':(64,245),'RM':(79,245)},
 210:{'LI':(192,180),'LO':(144,182),'RI':(229,181),'RO':(244,181),'LM':(206,244),'RM':(224,245)},
 80:{'RI':(52,179),'RO':(68,184)},
 190:{'LI':(229,178),'LO':(207,184)},
}
# Shared approximate source registration; crown apex x measured from actual
# image, not from a candidate. Each frame shift has only a small uncertain
# range because source clips themselves can drift (do not fit a local warp).
crownX={0:140,50:140,80:140,140:140,190:146,210:144}
frames=[50,80,190,210]
# Orthographic x = c + X cos(theta) - Z sin(theta) in pixel equivalents.
# One shape depth per mirrored landmark family, yaw for each observed frame.
# Symmetric canthi separations determine oblique yaw independently of depth.
fam={'I':0,'O':1,'M':2}
X0={k:v[0]-140 for k,v in F0.items()}
weights={'I':1.,'O':.9,'M':.65}
def predict(x,f,k):
 th=np.deg2rad(x[3+frames.index(f)]);z=x[fam[k[1]]];shift=crownX[f]-140+x[7+frames.index(f)]
 return 140+shift+X0[k]*np.cos(th)-z*np.sin(th)
def res(x):
 p=[]
 for f in frames:
  for k,(u,v) in obs[f].items():p.append(np.sqrt(weights[k[1]])*(predict(x,f,k)-u))
 # only soft bound against invented per-view shifts and wildly unsupported
 # yaw, not a hidden shape truth. Input angles merely source approximate.
 p.extend(x[7:]/2.)
 return np.array(p)
initial=[89,70,102,51,86,-86,-50,0,0,0,0]
bounds=([65,45,65,30,72,-105,-70,-4,-4,-4,-4],[116,108,120,70,105,-72,-30,4,4,4,4])
fit=least_squares(res,initial,bounds=bounds,loss='soft_l1',f_scale=2.5,max_nfev=500)
x=fit.x
camera={0:{'yaw':0.,'shiftX':0},140:{'yaw':180.,'shiftX':float(crownX[140]-140)}}
for f in frames:camera[f]={'yaw':float(x[3+frames.index(f)]),'shiftX':float(crownX[f]-140+x[7+frames.index(f)])}
rows=[]
for f in frames:
 for k,(u,v) in obs[f].items():rows.append({'frame':f,'landmark':k,'xObserved':u,'yObserved':v,'xPredicted':float(predict(x,f,k)),'dx':float(predict(x,f,k)-u),'dyVsFront':v-F0[k][1]})
# True source observable foreground mask in the common crop. Skin color
# segmentation only supplies contour evidence, not source depth/normal.
# Fill internal eyes/ink holes. No source mask pixels outside valid head/neck
# crop used, and the ear-bearing rows explicitly excluded for skull fit.
support={}
for f in [0,50,80,140,190,210]:
 a=np.asarray(Image.open(D/f'source-bare-{f}.jpg').resize((280,350)).convert('RGB'),int)
 m=((a[:,:,0]-a[:,:,2])>14)&(a[:,:,0]>125)
 m=binary_closing(m,iterations=2);m=binary_fill_holes(m)
 l,n=label(m);counts=np.bincount(l.ravel());counts[0]=0;m=l==np.argmax(counts)
 rr={}
 for y in range(42,327,2):
  xx=np.flatnonzero(m[y])
  if len(xx):rr[y]=[int(xx[0]),int(xx[-1])]
 support[f]={'rows':rr}
 # These masks are actual derived source diagnostics for internal evaluation,
 # no source pixels included in source-only repository artifacts.
 Image.fromarray(np.uint8(m)*255).save(D/f'base-source-mask-f{f}.png')
out={'scope':'Historical Willow source crop with manually observed actual visible corners; model-independent approximate camera hypothesis, not exact calibrated scan. Source camera ambiguity remains.',
 'camera':camera,'front':F0,'observations':obs,'depthFamiliesPxEstimate':dict(zip(['inner','outer','lip'],map(float,x[:3]))),
 'weightedRobustCost':float(fit.cost),'actualResidualRows':rows,'residualMedianAbsPx':float(np.median(abs(np.array([r['dx']for r in rows])))),'residualP95AbsPx':float(np.quantile(abs(np.array([r['dx']for r in rows])),.95)),
 'supportRows':support}
(D/'continuous-base-source-observations.json').write_text(json.dumps(out,indent=2)+'\n')
print('Estimated actual observation cameras',json.dumps(camera),'depth families',out['depthFamiliesPxEstimate'],'median/p95',out['residualMedianAbsPx'],out['residualP95AbsPx'])
print('largest residuals',sorted(rows,key=lambda r:-abs(r['dx']))[:5])
