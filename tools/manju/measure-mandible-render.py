"""Actual rendered external mandibular skin boundary, not a measurement
of a generated projected polyline. Restrict to raw source-only points
with visible background under the jaw; report source-qualified count,
missing pairs, and all paired errors. Current neck occlusion and internal
ink-line fit are separate diagnostics."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('arc_report',type=Path);p.add_argument('render',type=Path);p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'));from multiview import decode_local_video
cfg=json.loads(a.calibration.read_text())['config'];size=460;H=cfg['head_height_px'];step=1.75*H/size;cx,cy=cfg['image_center'];cy+=.235*H;left=cx-.875*H;top=cy-.875*H
F=decode_local_video(a.video,360,640);D=json.loads(a.arc_report.read_text())
def mask(im):
 r,g,b=np.array(im.convert('RGB')).astype(int).transpose(2,0,1);return (r-g>12)&(r-b>19)&(r>150)
def background(a):
 r,g,b=a.astype(int).T;return (g>205)&(abs(r-g)<16)&(abs(g-b)<16)
O=[];summary={}
for q in D['observations']:
 n=q['frame'];M=[mask(Image.open(a.render/f'{k}-{n}.png')) for k in (a.baseline,a.candidate)];err=[[],[]];attempt=0;missing=[]
 for x,y in q['xy']:
  xi=int(x);yi=round(y);below=F[n][yi+4:yi+8,xi];assert len(below)==4
  if background(below).sum()<3:continue
  attempt+=1;xx=round((x*2-left)/step);yy=(y*2-top)/step;bounds=[]
  for m in M:
   t=(m[:,xx-1:xx+2].sum(1)>=2);j0=round(yy);k=[j for j in range(j0-13,j0+14) if np.all(t[j-4:j]) and not t[j:j+2].any()]
   bounds.append(k[0]-.5 if k else None)
  if any(w is None for w in bounds):missing.append((x,y,bounds));continue
  for j,u in enumerate(bounds):err[j].append(abs(u-yy)*step/2)
 O.append(dict(frame=n,split=q['split'],source_qualified=attempt,paired=len(err[0]),old=float(np.mean(err[0])) if err[0] else None,new=float(np.mean(err[1])) if err[1] else None,missing=missing,old_errors=err[0],new_errors=err[1]))
for g in ['fit','holdout']:
 z=[q for q in O if q['split']==g];e=[q for q in z if q['paired']]
 assert e,'No paired external edge evidence'
 summary[g]=dict(views=len(e),source_qualified=sum(q['source_qualified'] for q in z),paired=sum(q['paired'] for q in z),old=float(np.mean(np.concatenate([q['old_errors'] for q in e]))),new=float(np.mean(np.concatenate([q['new_errors'] for q in e]))))
(a.render/'actual-external-jaw-errors.json').write_text(json.dumps({'scope':'external lower jaw source points only with visible bright background below; raw fixed camera source half-resolution pixel boundary; not scored for neck-overlap or missing paired actual transitions','summary':summary,'frames':O},indent=2))
print(summary)
