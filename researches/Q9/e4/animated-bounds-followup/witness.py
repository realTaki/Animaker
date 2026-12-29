"""Source-safe actual screenshot montage, no source geometry/render changes."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;src=Image.open(D/'actual-board.png').convert('RGB');T=300
im=Image.new('RGB',(4*T,3*(T+28)+104),'white');d=ImageDraw.Draw(im)
f=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);b=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',24)
d.text((8,8),'Same actual native Willow geometry: stale culling vs verified bounds',font=b,fill='#14283c')
d.text((8,45),'A stock cache | B no cull | C recompute exact | D conservative joint boxes',font=f,fill='#37485a')
d.text((8,70),'C/D equal B on all 14 genuine frames, including actual blink/smile fallback. No geometry change.',font=f,fill='#37485a')
for j,(i,label) in enumerate([(4,'Walk .848s'),(5,'Walk .925s'),(7,'Native blink .44s')]):
 for k,arm in enumerate('ABCD'):
  x=k*T;y=104+j*(T+28);im.paste(src.crop((k*256,i*256,(k+1)*256,(i+1)*256)).resize((T,T),Image.Resampling.NEAREST),(x,y));d.text((x+3,y+T+5),label+' | '+arm,font=f,fill='#263747')
im.save(D/'actual-compact-witness.jpg',quality=95)
