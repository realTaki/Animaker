import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser()
p.add_argument('--video',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
out=args.out;out.mkdir(exist_ok=True,parents=True)
sha=hashlib.sha256(args.video.read_bytes()).hexdigest();assert sha=='e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b'
cap=cv2.VideoCapture(str(args.video));fps=cap.get(cv2.CAP_PROP_FPS);md=hashlib.sha256()
selected=set([*range(479,720,12),719,*range(560,578), *range(239,479,24),478,0,238])
imlist={};i=0
while True:
 ok,bgr=cap.read()
 if not ok:break
 md.update((hashlib.md5(bgr.tobytes()).hexdigest()+'\n').encode())
 if i in selected:imlist[i]=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
 i+=1
cap.release()
rec={'video_sha256':sha,'frame_count':i,'fps':fps,'decoded_ordered_bgr_md5_sha256':md.hexdigest(),'selected':sorted(imlist),'decoder':'OpenCV '+cv2.__version__}
print(rec)
assert i==720 and fps==24.0
# Exact match previous canonical visual verification.
assert md.hexdigest()=='5c67da7b26aae1dc4dd0e704dd4002ff70ed15595224ebead536a5bfe55fd8d4'
(out/'decode-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
font=ImageFont.load_default(size=14)
def make_board(indices,name,tilew=320,cols=4,crop=None):
 tileh=round(tilew*(720/1280 if crop is None else (crop[3]-crop[1])/(crop[2]-crop[0])))
 bh=tileh+24
 board=Image.new('RGB',(tilew*cols, bh*((len(indices)+cols-1)//cols)),(25,28,34));d=ImageDraw.Draw(board)
 for j,n in enumerate(indices):
  im=imlist[n]
  if crop is not None:im=im.crop(crop)
  im=im.resize((tilew,tileh),Image.Resampling.LANCZOS)
  y,x=divmod(j,cols);d.text((x*tilew+7,y*bh+3),f'frame {n}  |  {n/fps:.3f}s',font=font,fill='white');board.paste(im,(x*tilew,y*bh+24))
 board.save(out/name,quality=92,optimize=True)
make_board([*range(479,720,12),719],'body-overview.jpg',320,4)
make_board(list(range(560,578)),'body-discontinuity-full.jpg',480,3)
make_board([*range(239,479,24),478],'hair-overview.jpg',320,4)
# All selected adjacent source frames saved solely private for detailed annotation.
for j in range(560,578):imlist[j].save(out/f'frame-{j:03}.png')
