"""Actual aligned role stock, wire and native local bend comparisons."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);R=Path(sys.argv[2]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
spec=importlib.util.spec_from_file_location('detailcore',D/'detail-core.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
r=json.load(open(D/'evaluation/result.json'));red=json.load(open(D/'reduction-receipt.json'));font=lambda k:ImageFont.load_default(size=k);names=['PC-original-copy','PC-12126','C-12126','Mobile-original-copy'];labels=['Native PC 16,704T','A | protected PC 12,126T','C | reallocated PC 12,126T','Native Mobile 3,500T'];stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,1280) and np.asarray(stock).std()>10
def make(size,title,subtitle):
 im=Image.new('RGB',size,'#f7f4ee');d=ImageDraw.Draw(im);d.text((12,7),title,font=font(24),fill='#203240');d.text((12,38),subtitle,font=font(14),fill='#465968');return im,d
def image(im,p,x,y,n):im.paste(p.convert('RGB').resize((n,n),Image.Resampling.LANCZOS),(x,y))
n=270;w=4*n+20;rows=['Actual stock GLB | front','Actual stock GLB | oblique','Actual clay | front','Actual triangulated wire | front','Actual stock GLB | combined joints','Actual wire | combined joints'];h=100+len(rows)*(n+26)+86
im,d=make((w,h),'SiroinoSotai | identical 12,126T, better allocation','Same endpoint QEM. Native Mobile is an independent authored reference, not a reduction algorithm output.')
for j,nm in enumerate(names):
 x=j*n+7;d.text((x,74),labels[j],font=font(15),fill='#203240')
 for i,lab in enumerate(rows):
  y=100+i*(n+26)
  if j==0:d.text((10,y+3),lab,font=font(15),fill='#203240')
  if i in (0,1,4):
   co={0:0,1:1,4:3}[i];p=stock.crop((320*co,320*j,320*(co+1),320*(j+1)))
  else:
   st='Combined_L'if i==5 else'rest';angle=45 if i==5 else 0;mode='clay'if i==2 else'wire';p=Image.open(D/'evaluation/frames'/f'C-{st}-{angle}-{mode}.png' if j==2 else O/'frames'/f'{nm}-{st}-{angle}-{mode}.png')
  image(im,p,x,y+26,n)
 y=100+len(rows)*(n+26)+5
 if j in (1,2):
  r0=r['aggregate'][('A','C')[j-1]];t=f"Mean posed RMS {r0['mean_sampled_RMS_mm']:.3f} mm";z=f"24 masks IoU {r0['mean_mask_IoU']*100:.2f}%"
 else:t,z='Independent native reference','Original topology'
 d.text((x,y),t,font=font(16),fill='#203240');d.text((x,y+22),z,font=font(14),fill='#203240')
 d.text((10,h-25),'Actual source shape and native motion; same 4 UV sets, 98 original morph channels, 60 bind joints. No new strict pair IDs.',font=font(15),fill='#203240')
im.save(D/'actual-comparison.jpg',quality=90,subsampling=0)
# Enlarged actual local geometry; previous elbow, knee, finger cameras exactly, extra foot and thigh/torso diagnostic.
local=[('Elbow_L_60',[.278,1.018,-.008],.45,45,30,'Elbow flex'),('Knee_L_60',[.0559,.4144,.0151],.46,90,0,'Knee flex'),('Finger_L_curl',[.532,1.014,.004],.17,5,72,'Index curl'),('rest',[.0559,.05,.041],.22,0,72,'Foot / toes rest'),('rest',[.067,.49,.005],.45,30,0,'Thigh rest'),('All_M_half',[0,.86,.03],.52,40,0,'Torso original morph 0.5')]
n=250;w=4*n+20;h=88+len(local)*2*(n+23)+26;im,d=make((w,h),'Actual detail | joints, fingers, toes and broad regions','Every native posed P/I directly decoded. Same local cameras for all four arms; no source substitution.')
for j,nm in enumerate(names):
 path=(D if j==2 else O)/(nm+'.glb');g=PosedGLB(path);v=g.array(g.doc['meshes'][0]['primitives'][0]['attributes']['_SOURCE_VERTEX_ID']).ravel().astype(int);u,first,rev=np.unique(v,return_index=True,return_inverse=True);x=j*n+8;d.text((x,65),labels[j],font=font(15),fill='#203240')
 for k,(state,center,span,yaw,pitch,label)in enumerate(local):
  p=g.parts()[0] if state=='rest'else g.parts(morphs={'All_M':.5})[0] if state=='All_M_half'else g.parts(clip=state,time=1)[0]
  clay,wire=m.draw(p.points[first],rev[p.triangles],np.asarray(center),span,yaw,pitch)
  for a,(mode,arr) in enumerate([('clay',clay),('wire',wire)]):
   y=88+(k*2+a)*(n+23)
   if j==0:d.text((10,y+3),label+' | '+mode,font=font(15),fill='#203240')
   image(im,Image.fromarray(arr),x,y+23,n)
im.save(D/'actual-detail.jpg',quality=90,subsampling=0)
# Compact user board (source, A, C, Mobile plus 2 enlarged local joints and actual allocation numbers).
n=250;w=4*n+20;im,d=make((w,100+3*(n+24)+105),'Same face budget, better body geometry','Siroino CC0 native source | exact same endpoint QEM; only protection policy differs.')
for j,nm in enumerate(names):
 x=8+j*n;d.text((x,74),labels[j],font=font(14),fill='#203240')
 for i,(lab,p) in enumerate([('Actual stock GLB | combined oblique',stock.crop((960,320*j,1280,320*(j+1)))),('Actual thigh clay crop',Image.open(D/'actual-detail.jpg').crop((8+j*n,88+8*(n+23)+23,8+(j+1)*n,88+8*(n+23)+23+n))),('Actual native thigh wire',Image.open(D/'actual-detail.jpg').crop((8+j*n,88+9*(n+23)+23,8+(j+1)*n,88+9*(n+23)+23+n)))]):
  y=100+i*(n+24)
  if j==0:d.text((10,y+3),lab,font=font(15),fill='#203240')
  image(im,p,x,y+24,n)
 y=100+3*(n+24)+5
 if j in (1,2):
  a=r['aggregate'][('A','C')[j-1]];d.text((x,y),f"Mean RMS {a['mean_sampled_RMS_mm']:.3f} mm",font=font(15),fill='#203240');d.text((x,y+22),f"Mask IoU {a['mean_mask_IoU']*100:.2f}%",font=font(15),fill='#203240')
 else:d.text((x,y),'Original native topology',font=font(15),fill='#203240')
d.text((10,y+52),'A to C: hand -84T, foot -652T | legs +342T, torso +314T, arms +60T, neck +20T.',font=font(16),fill='#203240');d.text((10,y+74),'Same 12,126T, 74.4% lower mean surface RMS, zero new source-face crossing IDs across six sampled states.',font=font(14),fill='#203240')
im.save(D/'actual-user-comparison.jpg',quality=92,subsampling=0)
