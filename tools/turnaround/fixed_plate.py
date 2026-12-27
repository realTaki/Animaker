"""Fixed-camera comparison. Optionally include the eight drawing plates from
the author's chosen reference; unlike the three screenshots they have inferred
rather than physically calibrated camera angles. No rescaling of features."""
from pathlib import Path
import argparse
from PIL import Image,ImageDraw
from report import crop,panel,font
from bare import bare
from measure import measure

def plates(source,rows,out,groom):
 angles=[(0,0),(30,23),(45,40),(52,43),(56,50),(60,64),(75,82),(90,90)]
 out.mkdir(parents=True,exist_ok=True)
 for half,sub in enumerate((angles[:4],angles[4:])):
  w,h,legend=260,260,136
  sheet=Image.new('RGB',(legend+w*len(sub),64+(len(rows)+(source is not None))*(h+3)),(243,245,248));d=ImageDraw.Draw(sheet);d.text((10,9),'PILOT  /  stationary geometry study',font=font(18),fill='#273747')
  labels=(['Drawn guide'] if source else [])+[x[0] for x in rows]; 
  for row,label in enumerate(labels):
   y=61+row*(h+3);d.multiline_text((9,y+92),label,font=font(15),fill='#334457',spacing=4)
  for col,(guide,yaw) in enumerate(sub):
   x=legend+col*w;d.text((x+7,37),f'Guide {guide}°  /  camera {yaw}°',font=font(14),fill='#25364a')
   ims=([panel(Image.open(source),guide)] if source else [])+[Image.open(folder/(str(yaw)+'.png')) for label,folder in rows]
   for row,im in enumerate(ims):
    if groom=='bare':M=bare(im)[0]
    else:M=measure(im)
    z=crop(im,M);z.thumbnail((w,h));sheet.paste(z,(x,61+row*(h+3)))
  sheet.save(out/(f'{groom}-{half+1}.jpg'),quality=93)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--row',action='append',required=True,help='caption=render directory');p.add_argument('--reference',type=Path);p.add_argument('--groom',choices=['bare','dressed'],default='bare');a=p.parse_args()
 plates(a.reference,[(v.split('=',1)[0].replace('\\n','\n'),Path(v.split('=',1)[1])) for v in a.row],a.out,a.groom)
