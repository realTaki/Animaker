"""Measure true rendered crown silhouette at fixed calibrated source angles.
This is a dark-pixel proxy: highlights/background may affect row boundaries.
The row range is fixed before the edit and missing rows are explicitly retained.
R75 source frames are private input, not part of this repository.
"""
import argparse,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser(description=__doc__);p.add_argument('cameras',type=Path);p.add_argument('before',type=Path);p.add_argument('after',type=Path);a=p.parse_args();C=json.load(open(a.cameras));rows=[]
def dark(path):
 q=np.asarray(Image.open(path).convert('RGB')).astype(int);r,g,b=q.transpose(2,0,1)
 return (q.max(2)<155)&(q.min(2)>18)&(r-g<36)&(b-g>-17)
def edges(m,y):
 q=np.flatnonzero(m[y]);return [int(q.min()),int(q.max())] if len(q) else None
for v in C['fit']+C['holdout']:
 n=v['frame'];raw=a.before/f'raw-{n}.png';assert raw.read_bytes()==(a.after/f'raw-{n}.png').read_bytes(),f'Unmatched source frame {n}'
 R,A,B=[dark(p) for p in [raw,a.before/f'model-{n}.png',a.after/f'model-{n}.png']];records=[]
 for y in range(105,181,5):
  x,u,w=[edges(m,y) for m in(R,A,B)];records.append({'y':y,'source':x,'old':u,'new':w,'old_absolute_error_px':None if x is None or u is None else (abs(x[0]-u[0])+abs(x[1]-u[1]))/2,'new_absolute_error_px':None if x is None or w is None else (abs(x[0]-w[0])+abs(x[1]-w[1]))/2})
 common=[z for z in records if z['old_absolute_error_px'] is not None and z['new_absolute_error_px'] is not None];r0=int((R[105:181]!=A[105:181]).sum());r1=int((R[105:181]!=B[105:181]).sum());k0=int((R[175:295,100:420]!=A[175:295,100:420]).sum());k1=int((R[175:295,100:420]!=B[175:295,100:420]).sum());rows.append(dict(frame=n,split=v['split'],yaw_deg=v['yaw_deg'],measured_common_rows=len(common),old_mean_px=float(np.mean([r['old_absolute_error_px']for r in common])),new_mean_px=float(np.mean([r['new_absolute_error_px']for r in common])),old_dark_mismatch=r0,new_dark_mismatch=r1,old_forehead_mismatch=k0,new_forehead_mismatch=k1,rows=records))
out={'scope':'raw source / actual model threshold max<155 min>18 r-g<36 b-g>-17; x min/max at rows 105:180 step5; compared only jointly measurable rows, report missing and forehead separate; no source unseen yaw inferred','records':rows,'groups':{}}
for split in ['fit','holdout']:
 q=[r for r in rows if r['split']==split];s=[r for z in q for r in z['rows']if r['old_absolute_error_px'] is not None and r['new_absolute_error_px'] is not None];out['groups'][split]={'rows_measured':len(s),'rows_planned':16*len(q),'old_mean_px':float(np.mean([r['old_absolute_error_px'] for r in s])),'new_mean_px':float(np.mean([r['new_absolute_error_px'] for r in s])),**{k:sum(z[k]for z in q)for k in ['old_dark_mismatch','new_dark_mismatch','old_forehead_mismatch','new_forehead_mismatch']}}
(a.after/'crown-form-diagnostic.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['groups'],indent=2));print([(r['frame'],r['old_mean_px'],r['new_mean_px'])for r in rows])
font=lambda n:ImageFont.truetype('DejaVuSans.ttf',n);cols=[v for v in C['fit']+C['holdout']];cols.sort(key=lambda v:v['yaw_deg']);W=190;H=190;sheet=Image.new('RGB',(W*len(cols),3*(H+8)+45),'#f5f2ef');dr=ImageDraw.Draw(sheet);dr.text((8,4),'Actual fixed crown: original video / R74 / R75 physical geometry',font=font(17),fill='#322f3b')
for i,v in enumerate(cols):
 n=v['frame'];dr.text((i*W+6,28),f"{n} {v['yaw_deg']:.0f}° {v['split']}",font=font(13),fill='#322f3b');
 for j,path in enumerate([a.before/f'raw-{n}.png',a.before/f'model-{n}.png',a.after/f'model-{n}.png']):
  im=Image.open(path).convert('RGB').crop((82,75,438,430));im.thumbnail((W-4,H));sheet.paste(im,(i*W+2,48+j*(H+8)))
sheet.save(a.after/'crown-source-r74-r75.jpg',quality=84)
W,H=245,265;sel=[0,36,60,198];sheet=Image.new('RGB',(W*4,2*H+42),'#f5f2ef');dr=ImageDraw.Draw(sheet);dr.text((8,5),'Actual source above / fixed R75 3D below',font=font(18),fill='#322f3b')
for i,n in enumerate(sel):
 v=next(v for v in cols if v['frame']==n);dr.text((i*W+5,28),f"{n}, {v['yaw_deg']:.0f}°, {v['split']}",font=font(12),fill='#322f3b');
 for j,path in enumerate([a.before/f'raw-{n}.png',a.after/f'model-{n}.png']):
  im=Image.open(path).convert('RGB').crop((65,72,455,460));im.thumbnail((W-4,H));sheet.paste(im,(i*W+2,45+j*H))
sheet.save(a.after/'source-vs-r75-two-rows.jpg',quality=85)
