"""Actual colored source bust views in common measured model gauge. Retain
native image coordinates; display only source grid, no candidate alignment."""
from pathlib import Path
import cv2,json,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
video=R/'tasks/manju/inputs/turntables/gemini-full-body-with-hair.mp4'
reg=json.loads(Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_SHARED_BODY_WORK}/registration.json')).read_text())
A=Image.new('RGB',(760*3,780*2),'white')
dr=ImageDraw.Draw(A)
cap=cv2.VideoCapture(str(video));imgs={}
for i,(k,v) in enumerate(reg['views'].items()):
 f=int(k);cap.set(cv2.CAP_PROP_POS_FRAMES,f);q,b=cap.read();assert q
 rgb=b[:,:,::-1];Image.fromarray(rgb).save(D/f'source-film-f{f}.png')
 # zoom actual hair + bust; image axes display in raw original pixels.
 x0,y0,x1,y1=180,50,550,435
 tile=Image.fromarray(rgb[y0:y1,x0:x1]).resize((740,770),Image.Resampling.BILINEAR)
 p=ImageDraw.Draw(tile)
 for x in range(200,550,25):
  px=(x-x0)*2;p.line((px,0,px,770),fill=(190,190,190),width=1);p.text((px+2,8),str(x),fill='#101010')
 for y in range(75,435,25):
  py=(y-y0)*2;p.line((0,py,740,py),fill=(190,190,190),width=1);p.text((5,py+2),str(y),fill='#101010')
 p.rectangle((4,730,275,768),fill='#f9f9f9');p.text((8,741),f'Actual film f{f}, nominal yaw {v["yawNominal"]}',fill='#101010')
 A.paste(tile,(i%3*760,i//3*780))
A.save(D/'hair-source-grid.jpg',quality=91)
