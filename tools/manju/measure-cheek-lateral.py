"""Measure actual registered source/prior/sculpt skin edges on all selected
paired source rows, after capture-face-calibrated verified the true mesh
receipts. The target and comparison camera stay frozen."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('fit_report',type=Path);p.add_argument('render',type=Path);p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'));from multiview import decode_local_video
cfg=json.loads(a.calibration.read_text())['config'];size=460;H=cfg['head_height_px'];step=1.75*H/size;cx,cy=cfg['image_center'];cy+=.235*H;left=cx-.875*H;top=cy-.875*H
F=decode_local_video(a.video,360,640);fit=json.loads(a.fit_report.read_text());selected=next(x for x in fit['runs'] if x['amplitude']==fit['selected'])['frames']
def images(n):
 raw=Image.fromarray(F[n]).transform((size,size),Image.Transform.AFFINE,(step/2,0,left/2,0,step/2,top/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
 return [raw,*[Image.open(a.render/f'{k}-{n}.png').convert('RGB') for k in (a.baseline,a.candidate)]]
def mask(im):
 r,g,b=np.array(im).astype(int).transpose(2,0,1);return (r-g>12)&(r-b>19)&(r>150)
def edge(m,y):
 y=round((y-top)/step);v=[np.flatnonzero(ndimage.binary_closing(m[i],structure=np.ones(5))) for i in range(y-1,y+2)]
 v=[(d.min(),d.max()) for d in v if len(d)>8];return np.median(v,axis=0) if v else None
records=[]
for q in selected:
 M=list(map(mask,images(q['frame'])));err=[[],[]];width=[[],[]]
 for y in range(490,555,5):
  x=[edge(m,y) for m in M]
  if any(d is None for d in x):continue
  for j in (0,1):
   d=(x[j+1]-x[0])*step/H;err[j].extend(abs(d));width[j].append(abs(d[1]-d[0]))
 records.append(dict(frame=q['frame'],split=q['split'],yaw=q['yaw'],old=float(np.mean(err[0])),new=float(np.mean(err[1])),old_width=float(np.mean(width[0])),new_width=float(np.mean(width[1])),paired_rows=len(width[0])))
assert all(x['paired_rows']==13 for x in records),'Not all preregistered rows were measured; do not silently change sample'
summary={g:{k:float(np.mean([x[k] for x in records if x['split']==g])) for k in ('old','new','old_width','new_width')} for g in ('fit','holdout')}
(a.render/'cheek-actual-pixel-report.json').write_text(json.dumps({'scope':'actual frozen camera and raw source color skin extent, x sides rows490..550, selected source observations from fit-only amplitude scan; all 13 same rows per image','summary':summary,'records':records},indent=2))
print(summary)
