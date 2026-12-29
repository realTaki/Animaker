from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parents[1]
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',12)
for f in [0,15,30,45,60,75,89]:
 im=Image.open(D/f'source/frame{f}.png').convert('RGB')
 # Original coordinates in top/left margins; keep faint grid and unscaled pixels.
 def grid(box,name):
  l,t,r,b=box;w,h=r-l,b-t;p=Image.new('RGB',(w+36,h+30),'white');p.paste(im.crop(box),(36,30));over=Image.new('RGBA',p.size);d=ImageDraw.Draw(over)
  for x in range((l+19)//20*20,r,20):
   xx=x-l+36;d.line((xx,30,xx,h+30),fill=(250,70,70,45),width=1);d.text((xx+1,11),str(x),font=font,fill='black')
  for y in range((t+19)//20*20,b,20):
   yy=y-t+30;d.line((36,yy,w+36,yy),fill=(250,70,70,45),width=1);d.text((3,yy-5),str(y),font=font,fill='black')
  d.text((3,1),f'f{f}',font=font,fill='black')
  Image.alpha_composite(p.convert('RGBA'),over).convert('RGB').save(D/f'annotation/f{f}-{name}.png')
 grid((40,380,700,740),'face')
 grid((0,800,720,1260),'tips')
