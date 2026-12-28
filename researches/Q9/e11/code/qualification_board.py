"""Source-free chart of the two actual frozen qualification stages only."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from common import sha,dump
def main():
 p=argparse.ArgumentParser();p.add_argument('--v1',type=Path,required=True);p.add_argument('--v2',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 x=json.loads(a.v1.read_text());y=json.loads(a.v2.read_text());names=['torso','arm.L','arm.R','leg.L','leg.R']
 W,H=1440,700;im=Image.new('RGB',(W,H),(27,34,44));d=ImageDraw.Draw(im)
 font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',17);large=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',26)
 d.text((15,10),'Actual Q9/e11 support qualification | no body topology A/B evaluated',font=large,fill='white')
 d.text((15,48),'Teal = observed contiguous radial support  |  Orange = insufficient support  |  Eight rays per station',font=font,fill='white')
 for i,(stage,D)in enumerate([('Original six calibrated views: 222/328',x),('Axis-aware repair + four train views: 323/328',y)]):
  x0=15+i*715;d.text((x0,85),stage,font=font,fill='white')
  for j,name in enumerate(names):
   q=D[name];r=q['supports'];n=q['rays']-q['missing'];y0=118+j*102
   d.text((x0,y0),f"{name}  {n}/{q['rays']}    min {q['minimum_station_support']}/8",font=font,fill=(244,176,137)if q['minimum_station_support']<6 or q['missing']/q['rays']>.1 else 'white')
   for k,row in enumerate(r):
    for h,ok in enumerate(row):
     left=x0+k*75+h*8;d.rectangle((left,y0+30,left+6,y0+59),fill=(72,171,157)if ok else (236,134,93))
    d.text((x0+k*75,y0+65),str(k),font=font,fill='white')
 d.text((15,639),'Original support gates unchanged: each branch ≤10% missing AND each station ≥6/8. Both stages STOP.',font=font,fill=(241,183,153))
 d.text((15,667),'V2 arms and legs fully observed; one torso shoulder-near section remains 3/8. No candidate, no held evaluation.',font=font,fill='white')
 im.save(a.out,quality=93)
 print('actual aggregate support figure',sha(a.out))
if __name__=='__main__':main()
