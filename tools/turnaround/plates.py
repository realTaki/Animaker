"""Make unobscured, two-row plates: same head-height; no landmark warping.
The raw same-camera control vs current is a separate optional diagnostic.
"""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw
from report import crop,load,font,panel
def main():
 p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('obs',type=Path);p.add_argument('renders',type=Path);p.add_argument('output',type=Path);p.add_argument('--cameras',type=Path);a=p.parse_args()
 cameras=load(a.cameras)['cameraYaw'] if a.cameras else {};ref=Image.open(a.reference);obs=load(a.obs);new=load(str(a.renders)+'.json');a.output.mkdir(exist_ok=True,parents=True)
 for c,ys in enumerate([[0,30,45,52],[56,60,75,90]]):
  w,h=300,300; plate=Image.new('RGB',(82+4*w,48+2*(h+8)),(246,246,247));pen=ImageDraw.Draw(plate)
  for j,txt in enumerate(['Guide','Model']):pen.text((10,67+j*(h+8)),txt,font=font(16),fill='#25344a')
  for i,y in enumerate(ys):
   camera=cameras.get(str(y),y);x=82+w*i; label=f'{y}°' if camera==y else f'Guide {y}° / camera {camera}°';pen.text((x+10,13),label+('   validation' if y in [52,75] else ''),font=font(16),fill='#344157')
   for j,(im,pts) in enumerate([(panel(ref,y),obs[str(y)]),(Image.open(a.renders/f'{camera}.png'),new[str(camera)])]):
    study=crop(im,pts);study.thumbnail((w,h),Image.Resampling.LANCZOS);plate.paste(study,(x,45+j*(h+8)))
  plate.save(a.output/f'views-{c+1}.jpg',quality=94)
if __name__=='__main__':main()
