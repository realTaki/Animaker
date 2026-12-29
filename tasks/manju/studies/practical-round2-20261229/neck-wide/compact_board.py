"""Actual same-camera source/old/narrow-adaptive/wider profile comparison from frozen captures only."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import hashlib,json
D=Path(__file__).parent;A=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_ADAPTIVE_WORK}'));W,H=320,380
src=Image.open(D/'neck-close-source-old-new.jpg').convert('RGB');native=Image.open(D/'neck-close.png').convert('RGB');adaptive=Image.open(A/'neck-close.png').convert('RGB');clayN=Image.open(D/'neck-close-actual-clay-wire.jpg').convert('RGB');clayA=Image.open(A/'neck-close-actual-clay-wire.jpg').convert('RGB')
fnt=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',19);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',26);rowH=210;labelH=30;im=Image.new('RGB',(W*4,76+4*(rowH+labelH)),'white');d=ImageDraw.Draw(im);d.text((10,7),'Manju: widen the real neck transition, preserve the source-shaped upper shaft',font=bold,fill='#16202b');d.text((10,41),'Same actual cameras: held skin-edge MAE old 17.01px → narrow 7.49px → wide 0.97px',font=fnt,fill='#405066')
def tile(i,s,y):return s.crop((i*W,y+170,(i+1)*W,y+380)).resize((W,rowH),Image.Resampling.LANCZOS)
for j,i in enumerate([1,2,4]):
 pictures=[tile(i,src,44),tile(i,native,0),tile(i,adaptive,H),tile(i,native,H)]
 labels=['Actual source','Old overlap','Narrow adaptive','New wider profile']
 for k,(p,l) in enumerate(zip(pictures,labels)):
  y=76+j*(rowH+labelH);im.paste(p,(k*W,y));d.text((k*W+4,y+rowH+4),l,font=fnt,fill='#16202b')
for j,(i,p,l) in enumerate([(2,clayA,'Narrow physical side'),(2,clayN,'Wider physical side'),(4,clayA,'Narrow physical rear'),(4,clayN,'Wider physical rear')]):
 y=76+3*(rowH+labelH);im.paste(tile(i,p,44+H+24),(j*W,y));d.text((j*W+4,y+rowH+4),l,font=fnt,fill='#16202b')
im.save(D/'wide-profile-compact.jpg',quality=94);print(hashlib.sha256((D/'wide-profile-compact.jpg').read_bytes()).hexdigest())
