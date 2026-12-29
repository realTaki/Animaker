"""Actual fixed historical source contour evaluation; no source alignment, no retrofit.
Same old native model and single frozen local neck bridge.
"""
from pathlib import Path
import sys,time,hashlib,json
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,join
from render_views import Camera,raster
T=time.monotonic();sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();src=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));candidate=D/'candidate-neck-bridge.glb';assert sha(candidate)==json.loads((D/'candidate-freeze.json').read_text())['candidateSHA256'];M={'old':PosedGLB(src),'candidate':PosedGLB(candidate)};acq=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));a=np.load(acq);pre=json.load(open(acq.parent/'preflight.json'));scale=520/.273;axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];size=(800,620);shift=np.array([axis-310,top-400]);sets={'primaryFive':[0,45,70,90,138],'historical13':pre['frame_split']['shape_only_held']};neck=(int(round(top+(1.61064-1.365)*scale)),int(round(top+(1.61064-1.300)*scale)))
geom={}
for k,m in M.items():
 p=[q for q in m.parts()if not q.name.startswith('hair.')];P,F,o=join(p);geom[k]=(P,F,np.array([not q.two_sided for q in p])[o])

def met(s,p):
 a=s^binary_erosion(s);b=p^binary_erosion(p);return dict(iou=float((s&p).sum()/(s|p).sum()),meanSymmetricContourRawPx=float(.5*(distance_transform_edt(~a)[b].mean()+distance_transform_edt(~b)[a].mean())))
rows=[]
for name,frames in sets.items():
 for f in frames:
  ind=int(np.flatnonzero(a['frames']==f)[0]);s=a['mask'][ind];yaw=float(a['yaw'][f]);r={'sourceFrame':f,'split':name,'yawApprox':yaw};masks={}
  for k,(P,F,one)in geom.items():
   c=Camera([0,1.61064,0],800/scale,yaw,0,size);pr=c(P);pr[:,:2]+=shift;h,bar,z=raster(pr,F,size,one);p=h>=0;masks[k]=p;r[k]={'headCommonChinROI':met(s[:top+520],p[:top+520]),'neckBandRawRows':met(s[neck[0]:neck[1]],p[neck[0]:neck[1]])}
  r['nativeMaskChangePixels']={'whole':int(np.sum(masks['old']^masks['candidate'])),'aboveChin':int(np.sum(masks['old'][:top+520]^masks['candidate'][:top+520])),'neckBand':int(np.sum(masks['old'][neck[0]:neck[1]]^masks['candidate'][neck[0]:neck[1]]))};rows.append(r)
mean={s:{k:{reg:{m:float(np.mean([r[k][reg][m]for r in rows if r['split']==s]))for m in ('iou','meanSymmetricContourRawPx')}for reg in ('headCommonChinROI','neckBandRawRows')}for k in M}for s in sets}
gates={}
for k,m in mean.items():
 o=m['old']['headCommonChinROI'];n=m['candidate']['headCommonChinROI'];gates[k]={'headIoUDropLE1pp':n['iou']>=o['iou']-.01,'headContourIncreaseLEPoint5RawPx':n['meanSymmetricContourRawPx']<=o['meanSymmetricContourRawPx']+.5}
rec={'oldNativeSHA256':sha(src),'candidateSHA256':sha(candidate),'sourceAcquisitionSHA256':sha(acq),'sameHistoricalSourceGauge':{'rawCrop':[620,800],'crownRawY':top,'headCommonChinRawY':top+520,'axisRawX':axis,'sourcePixelsPerMeter':scale,'neckDescriptiveRawBand':neck},'actualSourceContourRows':rows,'aggregate':mean,'gates':gates,'elapsedSeconds':time.monotonic()-T,'scope':'Same original source images/old approximate camera, historical 5+13 comparison not blind, no camera/mask fitting. Same old shape outside measured native neck only. Neck ROI source includes clothes and approximate pose, descriptive only; head crop noninferiority gates. Real CPU native indexed geometry silhouette, separate actual ordinary stock image evidence.'};(D/'source-evaluation.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({'aggregate':mean,'gates':gates,'elapsedSeconds':rec['elapsedSeconds']},indent=2))
