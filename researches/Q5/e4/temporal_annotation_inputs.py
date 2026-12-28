"""Raw actual contiguous frames only. No candidate predictions or optical flow."""
import argparse,json,hashlib
from pathlib import Path
import cv2
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument("--video",type=Path,required=True);p.add_argument("--out",type=Path,required=True);args=p.parse_args()
D=args.out;D.mkdir(exist_ok=True,parents=True)
windows=[
 ("bald-control",20,31,(300,0,980,720),"control"),
 ("bald-eye-reveal",171,184,(300,0,980,720),"validation"),
 ("hair-first-side",328,341,(300,0,980,720),"validation"),
 ("hair-opposite-side",412,425,(300,0,980,720),"validation"),
 ("body-discovery",560,577,(445,0,835,720),"discovery"),
 ("body-rear-side",632,645,(445,0,835,720),"confirmation"),
 ("body-sword-reveal",647,660,(445,0,835,720),"confirmation"),
 ("body-return-front",707,719,(445,0,835,720),"confirmation"),
]
# Board filenames and frame roster only. Semantic physical cause not asserted.
allidx=set(f for _,a,b,_,_ in windows for f in range(a,b+1))
cap=cv2.VideoCapture(str(args.video));F={};i=0
while True:
 ok,frame=cap.read()
 if not ok:break
 if i in allidx:F[i]=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
 i+=1
assert i==720 and set(F)==allidx
font=ImageFont.load_default(size=16)
data={'source_sha256':hashlib.sha256(args.video.read_bytes()).hexdigest(),'windows':[],'annotation_scope':'J=clear abrupt 2D local appearance/shape discontinuity; V=ordinary plausible reveal/occlusion; S=ordinary smooth/stable; U=ambiguous. No physical causal certainty, exact yaw, or mesh truth. Mark independent broad pose/crop jump. Every adjacent pair included, no algorithm scores.'}
assert data['source_sha256']=='e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b'
for n,a,b,box,scope in windows:
 tw=250 if scope!='discovery' else 300;th=round(tw*(box[3]-box[1])/(box[2]-box[0]));C=4;h=th+24;rows=(b-a+1+C-1)//C
 im=Image.new('RGB',(tw*C,h*rows),(25,27,32));dr=ImageDraw.Draw(im)
 for j,f in enumerate(range(a,b+1)):
  r,c=divmod(j,C);im.paste(F[f].crop(box).resize((tw,th),Image.Resampling.LANCZOS),(c*tw,r*h+24));dr.text((c*tw+5,r*h+3),f'f{f} | {f/24:.3f}s',font=font,fill='white')
 path=D/f'{n}.jpg';im.save(path,quality=92,optimize=True)
 data['windows'].append(dict(name=n,frames_inclusive=[a,b],pairs=[[f,f+1]for f in range(a,b)],crop_xyxy=box,scope=scope,board=path.name,board_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
(D/'raw-annotation-roster.json').write_text(json.dumps(data,indent=2)+'\n');print('pairs',sum(len(x['pairs'])for x in data['windows']))
