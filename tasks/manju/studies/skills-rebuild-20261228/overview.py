from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import sys
D=Path(sys.argv[1]);full=Image.open(D/'full-body-source-actual.jpg');styled=Image.open(D/'styled-head-source-actual.jpg')
W=870;out=Image.new('RGB',(W,1505),'#f8f8f8');d=ImageDraw.Draw(out)
f=ImageFont.load_default(size=22);fs=ImageFont.load_default(size=14)
d.text((14,8),'Manju | actual reference / rebuilt GLB (WIP)',font=f,fill='#262739')
for col,i in enumerate([0,1,3]):
 for row,k in enumerate([0,1]):
  crop=full.crop((i*320,k*565,(i+1)*320,k*565+540));crop=crop.resize((280,462));out.paste(crop,(col*290+5,38+row*485));d.text((col*290+9,38+row*485+463),f'{["Reference film","Native GLB color"][row]} | {[0,45,180][col]} deg',font=fs,fill='#333')
for col,i in enumerate([0,1,2]):
 for row,k in enumerate([0,2]):
  crop=styled.crop((i*330,k*445,(i+1)*330,k*445+420)).crop((8,0,322,364));crop=crop.resize((207,239));out.paste(crop,(col*290+40,1008+row*246));d.text((col*290+6,1008+row*246),f'{["Source","GLB"][row]} {[0,45,90][col]} deg',font=fs,fill='#333')
out.save(D/'overview-user.jpg',quality=92)
