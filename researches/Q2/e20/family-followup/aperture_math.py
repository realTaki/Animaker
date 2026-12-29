"""Role-free visible eye aperture proxy: fixed observed iris mask + pale source texture, explicit uncertainty."""
import numpy as np
ROIS=[(65,182,165,266),(219,182,319,266)]
def measure_aperture(rgb,mask,iris,rois=ROIS):
 yy,xx=np.indices(mask.shape);q=rgb.astype(int)
 white=(q.min(2)>=220)&((q.max(2)-q.min(2))<=30)&mask&~iris
 ans=[];maps=[]
 for x0,y0,x1,y1 in rois:
  use=(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1);ss=white&use;ii=iris&use;aa=ss|ii;maps.append(aa)
  ys,xs=np.nonzero(aa)
  ans.append({'irisPixels':int(ii.sum()),'scleraLikePixels':int(ss.sum()),'unionPixels':int(aa.sum()),'robustVerticalSpanPx':0. if len(ys)<2 else float(np.quantile(ys,.95)-np.quantile(ys,.05)),'bbox':None if not len(ys)else [int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]})
 return ans,maps
def classify(a,neutral):
 assert len(a)==len(neutral)==2 and all(v['unionPixels']>0 and v['robustVerticalSpanPx']>0 for v in neutral)
 vals=[{'areaRatio':x['unionPixels']/y['unionPixels'],'heightRatio':x['robustVerticalSpanPx']/max(y['robustVerticalSpanPx'],1e-8),'irisRatio':x['irisPixels']/max(y['irisPixels'],1),'scleraRatio':x['scleraLikePixels']/max(y['scleraLikePixels'],1)}for x,y in zip(a,neutral)]
 if all(v['areaRatio']<=.15 and v['heightRatio']<=.2 for v in vals):c='closed'
 elif all(v['areaRatio']>=.25 and v['heightRatio']>=.25 for v in vals):c='open'
 else:c='ambiguous_or_asymmetric'
 return {'class':c,'relative':vals}
