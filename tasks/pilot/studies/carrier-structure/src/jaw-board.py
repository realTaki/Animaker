from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw,ImageFont
from scipy.ndimage import binary_fill_holes, label, binary_erosion
import json,sys
root=Path('study');W,H=480,520
cams=json.loads((root/'cameras.json').read_text()); b=np.array(Image.open(root/'baseline-actual.png').convert('RGB'))
c=np.array(Image.open(sys.argv[1]).convert('RGB')) if len(sys.argv)>1 else b
note=sys.argv[2] if len(sys.argv)>2 else 'baseline'
def part(a,j,i):return a[j*H:(j+1)*H,i*W:(i+1)*W]
def skin(a):
 return (a[:,:,0]>128)&(a[:,:,2]<80)
fr=skin(part(b,5,0));py=np.where(fr)[0];y0=int(py.min());y1=int(py.max())
s=(y1-y0)/505
# Single frontal calibration: source crown y179, source chin y684. All views share this transform.
def warped(f,yaw):
 im=Image.open(root/f'source-frame-{f:03}.png').convert('RGB')
 return np.asarray(im.transform((W,H),Image.Transform.AFFINE,(1/s,0,360-(W/2-12*np.sin(np.deg2rad(yaw)))/s,0,1/s,179-y0/s),resample=Image.Resampling.BILINEAR,fillcolor=(192,194,196)))
def srcmask(a):
 r,g,bb=a.astype(int).transpose(2,0,1)
 raw=(r-bb>14)&(r>115)&(g>75)&(bb>55)
 lab,n=label(raw);idx=np.bincount(lab.ravel());idx[0]=0
 return binary_fill_holes(lab==idx.argmax())
def boundary(a):return a&~binary_erosion(a)
def row_widths(mask,source):
 # source garment occludes lower neck; stop above visible ear base and compare common outer rows.
 rows=[]
 for y in range(y0+3,int(y0+s*(625-179))):
  xs=np.flatnonzero(mask[y]); ys=np.flatnonzero(source[y])
  if len(xs)>30 and len(ys)>30:rows.append((abs(xs[0]-ys[0])+abs(xs[-1]-ys[-1]))/2)
 return float(np.mean(rows)),len(rows)
def overlay(a,src,old,new):
 im=(a*.58+255*.42).astype(np.uint8)
 im[boundary(src)]=[30,200,70];im[boundary(old)]=[213,48,82];im[boundary(new)]=[35,112,238]
 return im
rows=6 if len(sys.argv)>1 else 4
height=350; width=322
board=Image.new('RGB',(6*width+128,rows*height+90),'#fff')
d=ImageDraw.Draw(board)
font=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf',20)
bold=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf',22)
d.text((8,6),'PILOT | Fixed cameras • original video • ordinary GLB',fill='#111',font=bold)
d.text((8,38),'Fixed front crop & shared depth-origin 12px  ·  green = source skin  ·  red = old contour  ·  blue = candidate',fill='#142e4b',font=font)
labels=['Source','Old stock','Old clay','Old contours'] if rows==4 else ['Source','Old stock','Candidate','Old clay','New clay','Contours']
for j,l in enumerate(labels):
 d.text((4,90+j*height+140),l,fill='#222',font=font)
metrics=[]
for i,q in enumerate(cams):
 a=warped(q['bare'],q['yaw']);src=srcmask(a);old=skin(part(b,5,i));new=skin(part(c,5,i))
 oldscore,nn=row_widths(old,src);newscore,_=row_widths(new,src)
 metrics.append(dict(id=q['id'],sourceFrame=q['bare'],rowEdgeMAE_old=oldscore,rowEdgeMAE_new=newscore,rows=nn,oldnewMaskIoU=float((old&new).sum()/(old|new).sum())))
 d.text((128+i*width+7,67),f"{q['id']} {oldscore:.1f} → {newscore:.1f}px" if rows==6 else f"{q['id']} {oldscore:.1f}px",fill='#111',font=font)
 ims=[a,part(b,1,i),part(b,3,i),overlay(a,src,old,new)] if rows==4 else [a,part(b,1,i),part(c,1,i),part(b,3,i),part(c,3,i),overlay(a,src,old,new)]
 for j,im in enumerate(ims):
  board.paste(Image.fromarray(im).resize((width,height),Image.Resampling.LANCZOS),(128+i*width,90+j*height))
board.save(root/f'{note}-paired.jpg',quality=92)
(root/f'{note}-source-contour.json').write_text(json.dumps(dict(scale=s,translation=[W/2-360*s,y0-179*s],singleFrontCrownY=y0,singleFrontChinIDY=y1,sourceHeight=505,rowsDomain='source y179..625 above garment, common skin widths',metrics=metrics),indent=2))
