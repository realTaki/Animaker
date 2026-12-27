"""Compare actual rendered skin-edge pixels in the exact reliable local
source rows used by a frozen-camera lower-face geometry fit.
"""
import argparse,sys,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage
import numpy as np
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('fit_report',type=Path);p.add_argument('render',type=Path);p.add_argument('--baseline',default='semantic-ear-retopo-fork');p.add_argument('--candidate',default='semantic-face-sculpt-retopo-fork');a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'));from multiview import decode_local_video
C=json.load(open(a.calibration));cfg=C['config'];size=460;H=cfg['head_height_px'];step=1.75*H/size;cx,cy=cfg['image_center'];cy+=.235*H;left=cx-.875*H;top=cy-.875*H;frames=decode_local_video(a.video,360,640);R=a.render;report=json.load(open(a.fit_report));selected={g:[v['frame'] for v in report['metrics'][g]['frames']] for g in ['fit','held']}
def raw(n):return Image.fromarray(frames[n]).transform((size,size),Image.Transform.AFFINE,(step/2,0,left/2,0,step/2,top/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226)).convert('RGB')
def mask(im):
 r,g,b=np.asarray(im.convert('RGB')).astype(int).transpose(2,0,1);return (r-g>12)&(r-b>19)&(r>150)
def edge(a,y):
 x=[]
 for k in range(y-1,y+2):
  q=np.flatnonzero(ndimage.binary_closing(a[k],structure=np.ones(5)))
  if len(q)>8:x.append([q.min(),q.max()])
 return np.median(x,axis=0) if x else None
st={'fit':[],'held':[]}
for group in st:
 for n in selected[group]:
  ims=[raw(n),Image.open(R/f'{a.baseline}-{n}.png').convert('RGB'),Image.open(R/f'{a.candidate}-{n}.png').convert('RGB')];ma=list(map(mask,ims));err=[[],[]]
  for y in range(470,635,5):
   iy=round((y-top)/step);q=[edge(b,iy) for b in ma]
   if not all(x is not None for x in q):continue
   if q[0][0]*step+left<109 or q[0][1]*step+left>601:continue
   for j in [0,1]:err[j].extend(abs(q[j+1]-q[0])*step/H)
  if err[0] and err[1]:st[group].append((n,float(np.mean(err[0])),float(np.mean(err[1]))))
 print(group,np.mean([r[1] for r in st[group]])*100,np.mean([r[2] for r in st[group]])*100)
(R/'lower-face-pixel-report.json').write_text(json.dumps(st,indent=2))
ids=[16,44,86,94,182,216];W=285;HH=235;sheet=Image.new('RGB',(6*(W+7)+10,3*(HH+30)+70),'#f6f2ef');d=ImageDraw.Draw(sheet);font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
d.text((8,8),'Actual calibrated lower face / source vs baseline vs fixed sculpt',font=font(22),fill='#302f40');d.text((8,36),'Frozen camera / no per-view shape correction / some views are holdouts',font=font(14),fill='#625b68')
xy=(round((130-left)/step),round((365-top)/step),round((590-left)/step),round((680-top)/step))
for i,n in enumerate(ids):
 x=8+i*(W+7);vs=[raw(n),Image.open(R/f'{a.baseline}-{n}.png'),Image.open(R/f'{a.candidate}-{n}.png')]
 d.text((x,56),f'#{n}',font=font(13),fill='#625b68')
 for j,im in enumerate(vs):
  y=74+j*(HH+30);q=im.crop(xy);q=q.resize((W,HH),Image.Resampling.LANCZOS);sheet.paste(q,(x,y));d.text((x,y+HH+4),['raw source','actual baseline','actual fixed sculpt'][j],font=font(12),fill='#625b68')
sheet.save(R/'lower-face-actual-closeups.jpg',quality=94)
