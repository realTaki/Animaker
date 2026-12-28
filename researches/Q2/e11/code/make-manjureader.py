"""Presentation-only camera handedness fix; exact frozen A/B geometry and source overlays."""
from pathlib import Path
import argparse,importlib.util,hashlib,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=importlib.util.spec_from_file_location('mf',ROOT/'manju-fit.py');mf=importlib.util.module_from_spec(s);s.loader.exec_module(mf)
def main():
 p=argparse.ArgumentParser();p.add_argument('--camera',type=Path,required=True);p.add_argument('--source-dir',type=Path,required=True);a=p.parse_args()
 f=json.load(open(ROOT/'manju'/'freeze.json'));assert sha(a.camera)==f['cameraSHA256'] and all(sha(ROOT/k)==v for k,v in f['files'].items())
 result=json.load(open(ROOT/'manju'/'result.json'));assert sha(ROOT/'manju'/'freeze.json')==result['freezeSHA256']
 M=mf.cams(a.camera);mf.depth_direction=lambda k,M:np.cross(M[str(k)][0][0],M[str(k)][0][1])/np.linalg.norm(np.cross(M[str(k)][0][0],M[str(k)][0][1]))
 near=mf.depth_direction(44,M);assert near[0]>.60 and near[1]<-.75
 A={n:np.load(ROOT/'manju'/f'{n}-private.npz') for n in 'AB'}
 B=Image.open(ROOT/'manju'/'actual-manju-ears.jpg').convert('RGB');d=ImageDraw.Draw(B);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
 frames=mf.OBS['trainB']+mf.OBS['check'];w=230;h=176;left=145;cols=4
 for j,k in enumerate(frames):
  r,c=divmod(j,cols);src=Image.open(a.source_dir/f'f{k:03d}.png').convert('RGB');xy=np.asarray(mf.O[str(k)]['arc']);mid=(xy.min(0)+xy.max(0))/2;box=(int(mid[0]-48),int(mid[1]-42),int(mid[0]+48),int(mid[1]+42))
  xx=left+c*w;yy=50+r*4*h;yaw=(M[str(k)][2]+180)%360-180
  d.rectangle((xx,yy,xx+w-2,yy+20),fill=(26,30,39));d.text((xx+5,yy+2),f'f{k} {yaw:.1f}° '+('fit' if k in mf.OBS['trainB'] else 'check'),font=font,fill='white')
  for i,n in enumerate('AB'):
   P,F=A[n]['P'],A[n]['I'];Q=mf.clay(P,F,k,M).crop(box).resize((165,145),Image.Resampling.LANCZOS);B.paste(Q,(xx+28,yy+(i+2)*h+23))
 B.save(ROOT/'manju'/'actual-manju-ears-reader.png')
 rr={'sourceBoardSHA256':sha(ROOT/'manju'/'actual-manju-ears.jpg'),'resultSHA256':sha(ROOT/'manju'/'result.json'),'readerSHA256':sha(ROOT/'manju'/'actual-manju-ears-reader.png'),'scope':'Correct source near-side reflection makes +cross(right,down) toward camera; old 2D fit/metrics and source overlays unchanged, actual clay panels re-rendered from frozen same candidate mesh; source yaw captions normalized to ±180.'}
 (ROOT/'manju'/'reader-receipt.json').write_text(json.dumps(rr,indent=2))
if __name__=='__main__':main()
