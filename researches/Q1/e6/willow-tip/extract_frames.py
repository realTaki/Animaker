"""Recreate the exact actual source crop roster; no source image synthesis."""
import argparse, json, hashlib
from pathlib import Path
import cv2
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('--output',type=Path,default=Path(__file__).parent);p.add_argument('--historical-crops',type=Path);a=p.parse_args()
source_sha=hashlib.sha256(a.video.read_bytes()).hexdigest()
assert source_sha=='e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b'
roster=json.loads((Path(__file__).parent/'source-roster.json').read_text());a.output.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1);cap=cv2.VideoCapture(str(a.video));actual=[]
for row in roster:
 f=row['frame'];cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
 assert tuple(im.shape)==(720,1280,3)
 crop=im[:,360:920].copy(); assert hashlib.sha256(crop.tobytes()).hexdigest()==row['decoded_pixels_sha256'],f
 out=a.output/f'f{f}.png';cv2.imwrite(str(out),crop)
 if a.historical_crops and row['old_pixels_exact'] is True:
  old=cv2.imread(str(a.historical_crops/f'head-f{f}-crop.png')); assert old is not None and (old==crop).all()
 actual.append({'frame':f,'encoded_same':hashlib.sha256(out.read_bytes()).hexdigest()==row['sha256'],'decoded_exact':True})
print(json.dumps(actual,indent=2))
