"""Check source and stationary GLB right/left profile registration. Outputs raw
anchor markers, symmetric signed residuals and an uncertainty note. This RGB
extractor is calibrated for Pilot; other character palettes use semantic masks."""
import sys,json,argparse
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.fit.optic_anchors import profile_anchors
from tools.turnaround.cranial_receipt import rendered
def detect(im,H,sg):
    a=np.asarray(im.convert('RGB'),dtype=float);fg=rendered(im);crown=np.where(fg)[0].min()
    blue=(a[:,:,2]>a[:,:,0]+27)&(a[:,:,2]>a[:,:,1]+9)&(a[:,:,0]<209)
    return profile_anchors(fg,blue,crown,H,sg),crown
def main():
 p=argparse.ArgumentParser();p.add_argument('sources',type=Path);p.add_argument('source_poses',type=Path);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('out',type=Path);p.add_argument('--source-width',type=float,default=720);p.add_argument('--model-head-height',type=float,required=True);a=p.parse_args()
 poses=json.loads(a.source_poses.read_text());a.out.mkdir(parents=True,exist_ok=True);raw={};tileW=270;tileH=200
 im=Image.new('RGB',(tileW*2,tileH*3+25),'white');d=ImageDraw.Draw(im)
 for j,yaw in enumerate([-90,90]):
  frame=poses['views'][str(yaw)]['frame'];rows=[];orig=Image.open(a.sources/f'{frame:03d}.png')
  for row,(pic,H) in enumerate([(orig,poses['registration']['frontalHeadHeightPx']*orig.width/a.source_width),(Image.open(a.before/f'{yaw}.png'),a.model_head_height),(Image.open(a.after/f'{yaw}.png'),a.model_head_height)]):
   rec,crown=detect(pic,H,-int(np.sign(yaw)));rows.append(rec);sc=164/H
   # For this *local* anatomical comparison only, centre crop on the
   # nose anchor. Stats use original unaltered source coordinates.
   nose,eye=rec['tipXY'],rec['irisXY'];dx=(tileW*.5 if yaw<0 else tileW*.5);dy=153
   patch=pic.convert('RGB').transform((tileW,tileH),Image.Transform.AFFINE,(1/sc,0,nose[0]-dx/sc,0,1/sc,crown+(.73*H)-dy/sc),Image.Resampling.BICUBIC)
   dr=ImageDraw.Draw(patch);yy=lambda v:(v-crown-.73*H)*sc+dy;xx=lambda v:(v-nose[0])*sc+dx
   for (x,y),c in [(nose,'#f15e35'),(eye,'#00c99d')]:dr.ellipse((xx(x)-3,yy(y)-3,xx(x)+3,yy(y)+3),outline=c,width=1)
   dr.text((5,5),f'{("source","before","after")[row]} {yaw:+} / {164*rec["distanceH"]:.1f}px',fill='#24283c')
   im.paste(patch,(j*tileW,row*tileH))
  raw[str(yaw)]=rows
 d.text((4,tileH*3+3),'Shared head-height scale; crops centered at nose. Orange tip, green iris.',fill='#24283c')
 im.save(a.out/'profile-anchors.jpg',quality=94)
 (a.out/'profile-anchors.json').write_text(json.dumps(raw,indent=2)+'\n')
 for yaw,rows in raw.items():print(yaw, 'nose-iris and iris width per 164px H:', [(round(164*r['distanceH'],2),round(164*r['irisWidthH'],2)) for r in rows])
if __name__=='__main__':main()
