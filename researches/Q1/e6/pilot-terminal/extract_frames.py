"""Decode exact actual Pilot hair-turn source, no generation or model geometry."""
from pathlib import Path
import sys,hashlib,json,cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(sys.argv[1]);D=Path(__file__).parent;p=R/'tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
frames=[int(x)for x in sys.argv[2:]] or [0,15,30,45,60,75,89]
g=cv2.VideoCapture(str(p));rows=[]
for f in frames:
 g.set(cv2.CAP_PROP_POS_FRAMES,f);ok,a=g.read();assert ok and a.shape==(1280,720,3)
 dest=D/f'source/frame{f}.png';assert cv2.imwrite(str(dest),a)
 rows.append({'frame':f,'encodedSHA':sha(dest),'pixelBGRSHA':hashlib.sha256(a.tobytes()).hexdigest(),'dimensions':[720,1280]})
(D/'source-roster.json').write_text(json.dumps({'sourcePath':'tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4','sourceSHA':sha(p),'fps':g.get(cv2.CAP_PROP_FPS),'frameCount':int(g.get(cv2.CAP_PROP_FRAME_COUNT)),'roster':rows,'scope':'exact original continuous hair segment frames only, no role mesh in observations'},indent=2))
# Source-only grid reference for correspondence reading. x/y labels are raw original image coordinates.
n=(len(frames)+3)//4;w,h=330,475;out=Image.new('RGB',(4*w,n*h),'white');d=ImageDraw.Draw(out)
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',18)
for i,f in enumerate(frames):
 im=Image.open(D/f'source/frame{f}.png').crop((0,100,720,1080)).resize((w,h-25),Image.Resampling.LANCZOS);x=(i%4)*w;y=(i//4)*h
 out.paste(im,(x,y+25));d.text((x+8,y+2),f'f{f}',font=font,fill='black')
out.save(D/'annotation/source-contact-sheet.jpg',quality=92)
