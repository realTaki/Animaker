"""Compose ordinary actual native screenshots, no new geometry or cosmetic rendering."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;v=D/'views';w,h=300,340
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',24)
s=Image.open(v/'head-stage-actual.jpg');a=Image.open(v/'bare-stock.png');out=Image.new('RGB',(1800,4*h+44),'#eef0f4');dr=ImageDraw.Draw(out)
dr.text((10,8),'Pilot · actual bare reference / round 2 native CC0-carrier adaptation color, clay, and wire',font=font,fill='#233b50')
out.paste(s.crop((0,0,1800,340)),(0,44));out.paste(a,(0,44+340))
out.save(v/'actual-bare-comparison.jpg',quality=91)
# Practical head/garment movement evidence same true native samples before/after source prior host correction.
ims=[Image.open(v/'motion-after-stock.png'),Image.open(v/'prior-assisted-motion-stock.png'),Image.open(v/'prior-repair-motion-stock.png')]
ww=500;hh=round(ims[0].height*ww/ims[0].width)
out=Image.new('RGB',(3*ww,hh+52),'#eef0f4');dr=ImageDraw.Draw(out)
for j,(im,t)in enumerate(zip(ims,['Motion fallback: zero garment','Prior-assisted: residual motion','Prior repair: fewer garment pairs'])):
 dr.text((j*ww+8,10),t,font=font,fill='#233b50');out.paste(im.resize((ww,hh),Image.Resampling.LANCZOS),(j*ww,52))
out.save(v/'actual-prior-motion-comparison.jpg',quality=92)
