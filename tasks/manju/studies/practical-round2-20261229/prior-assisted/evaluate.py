"""One actual frozen candidate evaluation. Source raw coordinate raster, no model fit or edits."""
from anatomical_fit import *
from scipy.ndimage import distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
import cv2
assert sha(D/'candidate-prior-assisted.glb')==json.loads((D/'candidate-freeze.json').read_text())['candidateSHA256']
C=PosedGLB(D/'candidate-prior-assisted.glb');obs=OBS;src=np.load(ACQ);models={'prior':OLD,'V5':A,'candidate':C};start=time.monotonic()

def render(m,f):
 pp=[p for p in m.parts()if not p.name.startswith(('new-hair.','hair.'))];p,F,o=join(pp);c=camera(f);xyz=c(p);xyz[:,:2]+=shift;hit,b,z=raster(xyz,F,size,np.array([not pp[i].two_sided for i in o]));return hit>=0

def met(a,b):
 A=a^binary_erosion(a);B=b^binary_erosion(b);return dict(iou=float((a&b).sum()/(a|b).sum()),meanSymmetricContourRawPx=float(.5*(distance_transform_edt(~A)[B].mean()+distance_transform_edt(~B)[A].mean())))
regset=set(obs['historicalRegressionFrames']);rows=[];scores=[]
for row in obs['observed']:
 f=row['frame'];split='historical-regression' if f in regset else'fit';a=scene(A,f,False);c=scene(C,f,False)
 for k in names:
  if k not in row:continue
  raw={'frame':f,'split':split,'part':k,'sourceBBox':row[k]}
  for arm,v in [('V5',a[k]),('candidate',c[k])]:
   raw[arm]={'actualVisibleBBox':v['bbox'],'actualVisiblePixels':v['count'],'bboxMAEPx':None if v['bbox'] is None else float(np.mean(abs(np.array(v['bbox'])-row[k]))) }
  rows.append(raw)
 i=int(np.flatnonzero(src['frames']==f)[0]);sm=src['mask'][i][:top+520];r={'frame':f,'yawApprox':float(YAW[f]),'split':split}
 for arm,m in models.items():r[arm]=met(sm,render(m,f)[:top+520])
 scores.append(r)

def aggregate(rs,k):
 q=[r[k]['bboxMAEPx']for r in rs];return None if any(v is None for v in q)else float(np.mean(q))
region={}
for split in ('fit','historical-regression'):
 region[split]={}
 for part in ('eye','ear'):
  q=[r for r in rows if r['part'].startswith(part) and r['split']==split];b=aggregate(q,'V5');c=aggregate(q,'candidate');region[split][part]={'N':len(q),'baselineMAEPx':b,'candidateMAEPx':c,'relativeGainPct':None if b is None or c is None or b==0 else (b-c)/b*100}
mean={s:{k:{v:float(np.mean([r[k][v]for r in scores if r['split']==s]))for v in ('iou','meanSymmetricContourRawPx')}for k in models}for s in ('fit','historical-regression')};held=mean['historical-regression'];# raw pixel strict gate, display .525x separately
res={'frozenCandidateSHA256':sha(D/'candidate-prior-assisted.glb'),'sourceSHA256':sha(ACQ),'fitAndHeldBBoxRows':rows,'sourceContourRows':scores,'aggregateBBox':region,'aggregateContour':mean,'gates':{'heldEyeRelativeGainGe15':region['historical-regression']['eye']['relativeGainPct'] is not None and region['historical-regression']['eye']['relativeGainPct']>=15,'heldEarRelativeGainGe15':region['historical-regression']['ear']['relativeGainPct'] is not None and region['historical-regression']['ear']['relativeGainPct']>=15,'heldWholeHeadIoUDropLE1pp':held['candidate']['iou']>=held['V5']['iou']-.01,'heldWholeHeadContourIncreaseLEPoint3RawPx':held['candidate']['meanSymmetricContourRawPx']<=held['V5']['meanSymmetricContourRawPx']+.3},'scope':'Original source 13 historic shape frames already seen, alternating source fit/held. Actual visible native owner region bbox, no membership changed/excluded after fit. Source axis/yaw/crown fixed. No old ear separate native geometry; old prior used only whole head outline in this score. Source aligned raw crop pixels; not metric truth, approximate camera and line-art extrema.','seconds':time.monotonic()-start}
(D/'source-evaluation.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({'bbox':region,'contours':mean,'gates':res['gates'],'seconds':res['seconds']},indent=2))
