#!/usr/bin/env python3
"""Prepare private external Willow observation inputs, never publish pixels.

Exact replay uses the six historical registered crops with SHA check. The
authorized original silent video can alternatively recreate the same
registration; decoder/resampling/JPEG differences mean this is a newly
derived set, NOT the exact historical screenshot/mask replay. No game assets.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
from PIL import Image
FRAMES={
 0:'0bd5a5d11a53c69071fb21c9a6a149298dff4711aa2e0ba48ffdf4846a2ea215',
 50:'982474b81471ca50943861f927e89ae8f8608cfdbd20225647b0a55e1bc22266',
 80:'0af955f907a3427d4d08ca9875bd1961f9557447dc10033d35f6da3e891aa17f',
 140:'fda75d232c4b594b7712bdc86748c4cc47f20ae4482cb4f8980b109aa1233b5d',
 190:'beffd6cc1094269609ce4447cdde3eb2a2a2eb16a475b1a491c29555cb05551d',
 210:'b28acc2dd82c389eea66b9919d65c77ab0e930943528b89c9c5d68080c44af1e'}
VIDEO='e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b'
ROOT=Path(__file__).resolve().parents[4]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__);g=a.add_mutually_exclusive_group(required=True);g.add_argument('--source-crops',type=Path);g.add_argument('--video',type=Path);a.add_argument('--out',type=Path,default=ROOT/'dist/face-semantic-study');args=a.parse_args()
 args.out.mkdir(parents=True,exist_ok=True)
 files={f:args.out/f'source-bare-{f}.jpg' for f in FRAMES}
 for p in files.values():
  if p.exists():raise SystemExit(f'refusing overwrite of current observation: {p}')
 receipt={'sourceVideoSha256':VIDEO,'frames':list(FRAMES),'cropSize':[840,1050],'registration280x350':'u=(x-640)*250/460+140; v=40+(y-52)*250/460','files':{}}
 if args.source_crops:
  src={f:args.source_crops/p.name for f,p in files.items()}
  for f,p in src.items():
   if sha(p)!=FRAMES[f] or Image.open(p).size!=(840,1050):raise ValueError(f'historical source crop mismatch: {f}')
  for f,p in src.items():shutil.copyfile(p,files[f])
  receipt['mode']='verified-exact-historical-registered-crops'
 else:
  import cv2
  assert sha(args.video)==VIDEO,'authorized source video SHA mismatch'
  cap=cv2.VideoCapture(str(args.video))
  try:
   assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))==(1280,720,720)
   for f in range(max(FRAMES)+1):
    ok,bgr=cap.read();assert ok,f
    if f not in FRAMES:continue
    im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    im=im.transform((840,1050),Image.Transform.AFFINE,(460/750,0,640-140*460/250,0,460/750,52-40*460/250),resample=Image.Resampling.BILINEAR,fillcolor=(0,0,0))
    im.save(files[f],quality=94)
  finally:cap.release()
  receipt['mode']='fresh-video-decoded-registration-not-historical-pixel-replay'
 for f,p in files.items():receipt['files'][str(f)]={'sha256':sha(p),'historicalSha256':FRAMES[f],'exactHistorical':sha(p)==FRAMES[f]}
 (args.out/'continuous-source-input-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(receipt['mode'],[r['exactHistorical']for r in receipt['files'].values()])
if __name__=='__main__':main()
