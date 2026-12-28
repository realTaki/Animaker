from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json,math
D=Path(__file__).resolve().parent;fr=[0,40,42,86,176,210];w,h=310,360;im=Image.open(D/'actual-fit-3arms.png').convert('RGB')
def source(f):return Image.open(D/('source-f040.png'if f==40 else '../source/crop-f%03d.png'%f)).convert('RGB')
def board(rows,name):
 c=Image.new('RGB',(6*w,len(rows)*(h+27)),'#f8f7f3');d=ImageDraw.Draw(c);font=ImageFont.load_default()
 for r,(label,kind) in enumerate(rows):
  yy=r*(h+27);d.text((8,yy+3),label,fill='#14213d',font=font)
  for j,f in enumerate(fr):
   d.text((j*w+8,yy+14),f'f{f:03d}'+(' TRAIN' if f in(0,40) else ' REGRESSION'),fill='#34465c',font=font)
   q=source(f)if kind=='src' else im.crop((j*w,kind*h,(j+1)*w,(kind+1)*h));c.paste(q,(j*w,yy+27))
 c.thumbnail((1600,1260));c.save(D/name,quality=92)
board([('ACTUAL SOURCE - front and oblique train; other frames historical same-video regression','src'),('BASE original visible front shell (no rear / ears / neck)',0),('MANUAL-POINT FIT - same original surface and same fixed cameras',1),('HRNET-POINT FIT - same source frames / model / controls; actual ordinary GLB',2)],'actual-fit-comparison.jpg')
board([('ACTUAL SOURCE','src'),('BASE actual common clay',3),('MANUAL fitted physical surface, same common clay',4),('HRNET fitted physical surface, same common clay',5)],'actual-fit-clay.jpg')
# Actual source annotation overlay, and actual assembled base/manual/HRNet
# ordinary renders with projected semantic control loci as explicit diagnostics.
input=json.loads((D/'hrnet-manual-train.json').read_text());res=json.loads((D/'hrnet-fit-receipt.json').read_text())
cams=json.loads((D/'../registered-cameras.json').read_text())['frames'];cams['40']=json.loads((D/'hrnet-f040-camera.json').read_text())
box=(35,145,280,311);scale=2;ww=(box[2]-box[0])*scale;hh=(box[3]-box[1])*scale
canvas=Image.new('RGB',(ww*2,4*(hh+24)),'#f8f7f2');draw=ImageDraw.Draw(canvas)
def point(p):return ((p[0]-box[0])*scale,(p[1]-box[1])*scale)
for i,f in enumerate([0,40]):
 for row,key in enumerate(['source','base','manual','hrnet']):
  if key=='source':p=source(f)
  else:p=im.crop((i*w,(row-1)*h,(i+1)*w,row*h))
  p=p.crop(box).resize((ww,hh));d=ImageDraw.Draw(p)
  if key=='source':
   for kind,col in [('manual','#0a77b7'),('hrnet','#c42327')]:
    for a in input[kind][str(f)]:
     x,y=point(a);d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2)
  else:
   ca=cams[str(f)];al=math.radians(ca['yaw'])
   for x,y,z in res['arms'][key]['landmarkWorldH']:
    a=[ca['centerX']+264*(x*math.cos(al)-z*math.sin(al)),180-264*(y-ca['centerY'])];x,y=point(a);d.ellipse((x-4,y-4,x+4,y+4),outline='#067c9d',width=2)
  yy=row*(hh+24);canvas.paste(p,(i*ww,yy+24));draw.text((i*ww+5,yy+3),f'f{f:03d} {key}: '+('manual cyan / HRNet red'if key=='source'else'projected semantic control loci'),fill='#14213d')
canvas.thumbnail((1040,1120));canvas.save(D/'actual-fit-point-overlay.jpg',quality=93)
