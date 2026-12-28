"""Compose exact already-rendered camera crops; no comparison registration."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
here=Path(__file__).resolve().parent
old=Image.open(here/'actual-roundtrip-color.jpg');new=Image.open(here/'modern-5.2.6/actual-roundtrip-color.jpg')
size=320;left=12;gap=12;width=3*size+4*gap;title=83;stride=size+31
board=Image.new('RGB',(width,title+3*stride+44),'#f6f8fb');d=ImageDraw.Draw(board)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf';f=ImageFont.truetype(font,16);b=ImageFont.truetype(bold,23)
d.text((left,9),'Same actual Pilot • Blender version fixes the API, not the shape',fill='#18212e',font=b)
d.text((left,39),'Fixed cameras • actual CPU indexed geometry / embedded albedo • head scale 1.12 → 1.00',fill='#455367',font=f)
for c,h in enumerate(['Native glTF','4.3.2 compatibility export','5.2.6 pristine export']):
 d.text((left+c*(size+gap),65),h,fill='#18212e',font=f)
for r,(idx,label) in enumerate([(0,'Neutral front • hair hidden'),(3,'Blink + jaw at 0.45 s • oblique'),(6,'Walk at 0.465 s • whole role')]):
 y=title+r*stride;d.text((left,y),label,fill='#455367',font=f)
 sy=60+idx*482+27
 for c,(im,sx) in enumerate([(old,12),(old,474),(new,474)]):
  pix=im.crop((sx,sy,sx+450,sy+450)).resize((size,size),Image.Resampling.LANCZOS);board.paste(pix,(left+c*(size+gap),y+25))
d.text((left,title+3*stride+13),'5.2.6 export: 106.47 s • 30 clips • original scale lost • 30/34 meshes fail the rest correspondence gate',font=f,fill='#18212e')
board.save(here/'comparison-summary.jpg',quality=93,subsampling=0)
