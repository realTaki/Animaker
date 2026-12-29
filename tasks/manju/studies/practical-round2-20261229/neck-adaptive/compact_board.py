"""Actual frozen same-camera source, old, short, long, adaptive comparison (no render)."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import hashlib,json
D=Path(__file__).parent;S=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_WORK}'));L=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_LONG_WORK}'));W,H=320,380
src=Image.open(D/'neck-close-source-old-new.jpg').convert('RGB');native=Image.open(D/'neck-close.png').convert('RGB');short=Image.open(S/'neck-close.png').convert('RGB');long=Image.open(L/'neck-close.png').convert('RGB');clayN=Image.open(D/'neck-close-actual-clay-wire.jpg').convert('RGB');clayL=Image.open(L/'neck-close-actual-clay-wire.jpg').convert('RGB')
cols=[1,2,4];fnt=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',20);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',24)
rowH=210;labelH=31;im=Image.new('RGB',(3*W,76+7*(rowH+labelH)),'white');d=ImageDraw.Draw(im);d.text((10,8),'Manju neck: source-shaped profile + adaptive native sampling',font=bold,fill='#16202b');d.text((10,40),'Same actual cameras: overlap → short → long → adaptive',font=fnt,fill='#405066')
def tile(i,s,y):return s.crop((i*W,y+170,(i+1)*W,y+380)).resize((W,rowH),Image.Resampling.LANCZOS)
for k,i in enumerate(cols):
 images=[tile(i,src,44),tile(i,native,0),tile(i,short,H),tile(i,long,H),tile(i,native,H),tile(i,clayL,44+H+24),tile(i,clayN,44+H+24)]
 labels=['Actual source','Native old overlap','Rejected short','Rejected long','Adaptive (WIP)','Long physical facets','Adaptive physical facets']
 for j,(im0,lab) in enumerate(zip(images,labels)):
  y=76+j*(rowH+labelH);im.paste(im0,(k*W,y));d.text((k*W+5,y+rowH+4),lab,font=fnt,fill='#16202b')
im.save(D/'neck-four-arm-compact.jpg',quality=94)
print(hashlib.sha256((D/'neck-four-arm-compact.jpg').read_bytes()).hexdigest())
