import argparse,json,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
parser=argparse.ArgumentParser();parser.add_argument('video',type=Path);parser.add_argument('calibration',type=Path);parser.add_argument('arc_report',type=Path);parser.add_argument('render',type=Path);a=parser.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'));from multiview import decode_local_video
out=a.render;C=json.loads(a.calibration.read_text());cfg=C['config'];D=json.loads(a.arc_report.read_text());F=decode_local_video(a.video,360,640)
s=460;H=cfg['head_height_px'];step=1.75*H/s;cx,cy=cfg['image_center'];cy+=.235*H;left=cx-.875*H;top=cy-.875*H
def raw(n):return Image.fromarray(F[n]).transform((s,s),Image.Transform.AFFINE,(step/2,0,left/2,0,step/2,top/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226)).convert('RGB')
def dark(a):
 r,g,b=a.astype(int).transpose(2,0,1);return (r<158)&(g<128)&(b<128)
records=[]
for q in D['observations']:
 n=q['frame'];R=F[n].astype(int);M=[np.array(Image.open(out/f'{k}-{n}.png').convert('RGB')) for k in ['tone2','ink']];dist=[distance_transform_edt(~dark(m)) for m in M];actual=[];seen=set()
 for x,y in q['xy']:
  x=int(x);y=round(y);line=R[y-3:y+4,x-1:x+2];rr,gg,bb=line.transpose(2,0,1);mm=(rr<165)&(gg<135)&(bb<135)
  if not mm.any():continue
  # Source-only dark line location within the already registered jaw
  # observation strip, not lower neck shadow or general whole-face ink.
  where=np.argwhere(mm);k=where[np.argmin(np.linalg.norm(line[mm],axis=1))];xx=x-1+int(k[1]);yy=y-3+int(k[0]);key=(xx,yy)
  if key in seen:continue
  seen.add(key);a=round((xx*2-left)/step);b=round((yy*2-top)/step)
  actual.append([min(12.,float(d[b,a]*step/2)) for d in dist])
 a=np.array(actual);records.append(dict(frame=n,split=q['split'],source_samples=len(a),tone=float(a[:,0].mean()) if len(a) else None,ink=float(a[:,1].mean()) if len(a) else None,values=a.tolist()))
summary={}
for g in ['fit','holdout']:
 v=[q for q in records if q['split']==g and q['source_samples']];x=np.concatenate([np.array(q['values']) for q in v]);summary[g]=dict(views=len(v),source_samples=len(x),tone=float(x[:,0].mean()),ink=float(x[:,1].mean()),within_2=(x<=2).mean(0).tolist())
report={'scope':'source-only dark ink transition observations within actual mandible arc band; distance to nearest actual dark line pixels in identical fixed camera, capped 12 halfres source px; appearance diagnostic only, not proof of shape or no false positives','summary':summary,'records':records};(out/'jaw-ink-source-report.json').write_text(json.dumps(report,indent=2));print(summary)
# source, true physical shadow-only, real surface-stroke comparison
ids=[226,16,44,56,216,94];W=255;HH=185;sheet=Image.new('RGB',((W+8)*len(ids)+12,3*(HH+28)+98),'#f6f2ef');d=ImageDraw.Draw(sheet);font=lambda z:ImageFont.truetype('DejaVuSans.ttf',z);d.text((9,8),'Source / fixed material / conformal real lower outline',font=font(22),fill='#292737');d.text((9,37),'Same actual head geometry and fixed vertex tones; thin ink attached to existing physical subdivided jaw edges.',font=font(14),fill='#625b68')
xy=(round((135-left)/step),round((420-top)/step),round((586-left)/step),round((750-top)/step))
for i,n in enumerate(ids):
 x=8+i*(W+8);q=next(v for v in C['fit']+C['holdout'] if v['frame']==n);d.text((x,65),f"#{n} {q['split']}",font=font(14),fill='#625b68')
 for j,im in enumerate([raw(n),Image.open(out/f'tone2-{n}.png').convert('RGB'),Image.open(out/f'ink-{n}.png').convert('RGB')]):
  y=83+j*(HH+28);sheet.paste(im.crop(xy).resize((W,HH),Image.Resampling.LANCZOS),(x,y));d.text((x,y+HH+2),['source raw','actual tone-only','actual fixed jaw ink'][j],font=font(13),fill='#625b68')
sheet.save(out/'jaw-ink-source-actual.jpg',quality=94);sheet.thumbnail((750,555));sheet.save(out/'jaw-ink-source-actual-small.jpg',quality=94)
