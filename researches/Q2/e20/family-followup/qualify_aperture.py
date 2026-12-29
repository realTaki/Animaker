"""Source training-pixels only and independently known original basis endpoints.
No prior fit coefficients, true target mesh, author weights or held rasters read."""
from pathlib import Path
import sys,json,hashlib,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;O=D.parent;sys.path.insert(0,str(O))
from model import Model,KEYS,TRAIN
M=Model();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
obs=json.loads((O/'observations/observation-lock.json').read_text())
# Front eye windows chosen from genuine neutral source prior, pre-specified broadly contain upper/lower lids and iris.
front_rois=[(65,182,165,266),(219,182,319,266)]
def aperture(rgb,mask,iris,rois):
 yy,xx=np.indices(mask.shape);q=rgb.astype(int)
 # Native unlit visible sclera-like pale pixel (not native true component). Only inside actual source silhouette, not background.
 white=(q.min(2)>=220)&((q.max(2)-q.min(2))<=30)&mask&~iris
 ans=[];allM=np.zeros(mask.shape,bool);wh=np.zeros(mask.shape,bool)
 for x0,y0,x1,y1 in rois:
  use=(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1);ss=white&use;ii=iris&use;aa=ss|ii;wh|=ss;allM|=aa
  ys,xs=np.nonzero(aa)
  ans.append({'irisPixels':int(ii.sum()),'scleraLikePixels':int(ss.sum()),'unionPixels':int(aa.sum()),'robustVerticalSpanPx':0. if len(ys)<2 else float(np.quantile(ys,.95)-np.quantile(ys,.05)),'bbox':None if not len(ys)else [int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]})
 return ans,allM,wh
neutral=M.render(M.P,0);n,nmask,nwh=aperture(neutral['rgb'],neutral['masks']['silhouette'],neutral['masks']['iris'],front_rois)
def classify(a):
 vals=[{'areaRatio':x['unionPixels']/y['unionPixels'],'heightRatio':x['robustVerticalSpanPx']/max(y['robustVerticalSpanPx'],1e-8),'irisRatio':x['irisPixels']/y['irisPixels'],'scleraRatio':x['scleraLikePixels']/max(y['scleraLikePixels'],1)}for x,y in zip(a,n)]
 if all(v['areaRatio']<=.15 and v['heightRatio']<=.2 for v in vals):c='closed'
 elif all(v['areaRatio']>=.25 and v['heightRatio']>=.25 for v in vals):c='open'
 else:c='ambiguous_or_asymmetric'
 return {'class':c,'relative':vals}
out={'neutral':{'measures':n,'class':classify(n)},'actualTrainSourceCases':{},'actualKnownNativeBasisEndpoint':{},'thresholds':{'white_min_channel':220,'white_max_minus_min':30,'closedAreaRatioMax':.15,'closedHeightRatioMax':.2,'openAreaRatioMin':.25,'openHeightRatioMin':.25},'frontROI':front_rois,'scope':'Actual exact source train RGB/visible iris mask only; source-assisted oracle labels retained. Front aperture union of true visible iris and pale texture pixels is an observation proxy, not true hidden physical opening. Native basis endpoint render uses original known native key P+d only; not inferred candidates.'}
panels=[('Neutral prior',neutral['rgb'],nmask,nwh)]
for c in ('case01','case02'):
 def im(k):
  p=O/f'observations/{c}-0-{k}.png';q0=obs['observations'][c]['0'];assert sha(p)==(q0['rgbSHA']if k=='rgb'else q0[k]['sha256']);return np.asarray(Image.open(p))
 rgb=im('rgb');m=im('silhouette')>0;i=im('iris')>0;a,a0,w=aperture(rgb,m,i,front_rois);out['actualTrainSourceCases'][c]={'measures':a,'classification':classify(a)};panels.append((c+' observed',rgb,a0,w))
for key in [k for k in KEYS if k.startswith('EYE_') or k=='PUPIL_round']:
 w=np.zeros(len(KEYS));w[KEYS.index(key)]=1.;rr=M.render(M.points(w),0);a,a0,wh=aperture(rr['rgb'],rr['masks']['silhouette'],rr['masks']['iris'],front_rois);out['actualKnownNativeBasisEndpoint'][key]={'measures':a,'classification':classify(a)};panels.append((key,rr['rgb'],a0,wh))
W,H=240,240;B=Image.new('RGB',(W*len(panels),H*2+100),'#eef1f4');d=ImageDraw.Draw(B);Font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
d.text((10,7),'Actual observed visible eye aperture vs original native basis end states',font=Font(28),fill='#203850');d.text((10,42),'Original training views only; cyan = observed iris+sclera-like union, yellow = pale texture sclera-like pixels. No target truth or held images.',font=Font(18),fill='#203850')
for i,(name,rgb,aa,ww) in enumerate(panels):
 x=i*W;a=rgb.copy();a[aa]=[20,170,200];a[ww]=[255,204,30]
 d.text((x+4,78),name,font=Font(16),fill='#203850');B.paste(Image.fromarray(rgb).resize((W,H)),(x,100));B.paste(Image.fromarray(a).resize((W,H)),(x,100+H))
B.save(D/'results/actual-aperture-observability.jpg',quality=91,optimize=True)
out['boardSHA']=sha(D/'results/actual-aperture-observability.jpg');(D/'results/aperture-qualification.json').write_text(json.dumps(out,indent=2))
for k,v in list(out['actualTrainSourceCases'].items())+list(out['actualKnownNativeBasisEndpoint'].items()):print(k,v['classification'])
