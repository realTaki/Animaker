"""Recreate exact authorized Willow reference crops from the provided source video.
No download; no third-party data. Verify actual source bytes before decoding.
"""
import os,hashlib,json,cv2
from PIL import Image
from pathlib import Path
R=Path(__file__).resolve().parent.parent;I=json.loads((R/'inputs-receipt.json').read_text());video=Path(os.environ['WILLOW_VIDEO']);assert hashlib.sha256(video.read_bytes()).hexdigest()==I['source_video_sha256'];O=R/'observations';O.mkdir(exist_ok=True);v=cv2.VideoCapture(str(video));ids={k:set(v)for k,v in I['frames'].items()};n=0;done={}
while True:
 ok,a=v.read()
 if not ok:break
 for kind,ks in ids.items():
  if n not in ks:continue
  img=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)).crop(tuple(I['source_frame_crops'][kind]));p=O/f'{kind}-f{n:03}-crop.png';img.save(p);h=hashlib.sha256(p.read_bytes()).hexdigest();done[p.name]=h
 n+=1
assert n==720 and len(done)==sum(map(len,ids.values()));diff={k:[I['expected_source_crop_png_sha256'][k],h]for k,h in done.items()if I['expected_source_crop_png_sha256'][k]!=h};print('actual',len(done),'decoded crops; mismatches',diff)
if diff:raise ValueError('Original frame crop bytes differ; use matching Pillow/video decode environment or inspect pixel evidence before replay')
