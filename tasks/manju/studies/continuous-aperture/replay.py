"""Portable path and authorized input adapter; original modeling sources remain
byte exact. Replays the one frozen core M5 candidate, not M1 comparison fitting.
Optional M1 inputs let the original three-shape readback/contour run separately."""
from pathlib import Path
import sys,argparse,hashlib,shutil,runpy,importlib.util,json
import cv2
from PIL import Image
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(p,h):
 if sha(p)!=h:raise ValueError(f'Source hash mismatch: {p.name}')
def load(name,p,h):
 need(p,h);spec=importlib.util.spec_from_file_location(name,p)
 m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
 return m
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--m1',type=Path,help='Optional original M1 working directory (macro-fit.npz and cage-inspect.json only)');a=ap.parse_args();r=a.repo.resolve();o=a.out.resolve()
 if o.exists() and any(o.iterdir()):raise ValueError('Use a new empty output directory')
 o.mkdir(parents=True,exist_ok=True);(o/'source').mkdir(exist_ok=True)
 source=r/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4';cams=json.loads((D/'registered-cameras.json').read_text());need(source,cams['sourceVideoSha256'])
 # Exact original OpenCV BGR decode and Pillow RGB encode/crop, no hidden source copy.
 cap=cv2.VideoCapture(str(source))
 for i in sorted(map(int,cams['frames'])):
  cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,f=cap.read()
  if not ok:raise ValueError(f'Missing actual frame {i}')
  p=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB));full=o/'source'/f'f{i:03d}.png';p.save(full);need(full,cams['frames'][str(i)]['sourceFrameSha256'])
  crop=o/'source'/f'crop-f{i:03d}.png';p.crop((60,40,680,760)).resize((310,360),Image.Resampling.LANCZOS).save(crop);need(crop,cams['frames'][str(i)]['rgbCropSha256'])
 cap.release()
 load('strict_crossing_gate',r/'base/qa/strict_crossing_gate.py','21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8')
 load('planar_surface_cut',r/'tasks/willow/studies/semantic-face-patch/planar_surface_cut.py','a01db9384fccc52a8db23e40d8b1b50587bf7095f1ba55006697987da4d7dbb6')
 for f in ('fresh-carrier.py','m5-aperture.py','m5-aperture-pack.py','m5-aperture-readback.py','coarse-guide.json','m3-carrier-receipt.json','registered-cameras.json'):
  shutil.copyfile(D/f,o/f)
 for f in ('fresh-carrier.py','m5-aperture.py','m5-aperture-pack.py'):runpy.run_path(str(o/f),run_name='__main__')
 need(o/'m5-aperture.glb','d39b6f855c4e2658aa1b8a0542943d2d94d65ee49579367c12beb6d60b6a8472')
 if a.m1:
  for f in ('macro-fit.npz','cage-inspect.json'):shutil.copyfile(a.m1/f,o/f)
  runpy.run_path(str(o/'m5-aperture-readback.py'),run_name='__main__')
  need(o/'m5-actual-readback.json',sha(D/'m5-actual-readback.json'))
 print('Frozen actual M5 GLB reproduced exactly; whole-head art remains rejected.')
if __name__=='__main__':main()
