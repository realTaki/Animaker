"""One compact actual native same-camera summary (no new render)."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import hashlib,json
D=Path(__file__).parent;O=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_WORK}'));W,H=320,380
src=Image.open(D/'neck-close-source-old-new.jpg').convert('RGB');native=Image.open(D/'neck-close.png').convert('RGB');old=Image.open(O/'neck-close.png').convert('RGB');clay1=Image.open(D/'neck-close-actual-clay-wire.jpg').convert('RGB');clay0=Image.open(O/'neck-close-actual-clay-wire.jpg').convert('RGB')
# Same source and actual prior/current matching cameras; show oblique, true side, rear.
cols=[1,2,4];x0=260;x1=380;crop=(0,0,W,H);fnt=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',20);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',25)
rowH=210;labelH=31;im=Image.new('RGB',(3*W,76+6*(rowH+labelH)),'white');d=ImageDraw.Draw(im);d.text((10,8),'Manju neck: preserve actual old shaft, repair lower body-side opening',font=bold,fill='#16202b');d.text((10,40),'Same cameras • old overlap → short rejection → longer rejection',font=fnt,fill='#405066')
def tile(i,s,y,y0,y1):return s.crop((i*W,y+y0,(i+1)*W,y+y1)).resize((W,rowH),Image.Resampling.LANCZOS)
for k,i in enumerate(cols):
 images=[tile(i,src,44,170,380),tile(i,native,0,170,380),tile(i,old,H,170,380),tile(i,native,H,170,380),tile(i,clay0,44+H+24,170,380),tile(i,clay1,44+H+24,170,380)]
 labels=['Actual reference','Old overlap (231 strict)','Rejected short stock','Long stock (0 strict)','Short physical facets','Long physical facets']
 for j,(t,lab) in enumerate(zip(images,labels)):
  y=76+j*(rowH+labelH);im.paste(t,(k*W,y));d.text((k*W+5,y+rowH+4),lab,font=fnt,fill='#16202b')
im.save(D/'neck-three-arm-compact.jpg',quality=94)
print(hashlib.sha256((D/'neck-three-arm-compact.jpg').read_bytes()).hexdigest())
