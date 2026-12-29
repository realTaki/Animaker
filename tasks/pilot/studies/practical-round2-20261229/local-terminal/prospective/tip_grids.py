from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',12)
for f in [26,41,57,72]:
 im=Image.open(D/f'source/frame{f}.png').convert('RGB');l,t,r,b=0,800,720,1260;w,h=r-l,b-t
 p=Image.new('RGB',(w+36,h+30),'white');p.paste(im.crop((l,t,r,b)),(36,30));over=Image.new('RGBA',p.size);d=ImageDraw.Draw(over)
 for x in range(l,r,20):
  xx=x-l+36;d.line((xx,30,xx,h+30),fill=(250,70,70,45));d.text((xx+1,11),str(x),font=font,fill='black')
 for y in range(t,b,20):
  yy=y-t+30;d.line((36,yy,w+36,yy),fill=(250,70,70,45));d.text((3,yy-5),str(y),font=font,fill='black')
 d.text((3,1),f'f{f}',font=font,fill='black')
 Image.alpha_composite(p.convert('RGBA'),over).convert('RGB').save(D/f'annotation/f{f}-tips.png')
