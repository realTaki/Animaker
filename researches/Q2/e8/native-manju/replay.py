"""Portable adapter for exact actual native Manju three-arm fit. Existing
private role source video and canonical prior camera/guide are external inputs;
do not distribute video, GLB, generated geometry, model weights or frame assets."""
from pathlib import Path
import argparse,sys,hashlib,json,importlib.util,runpy,shutil
import numpy as np,cv2
from PIL import Image
from scipy import ndimage as ndi
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(p,h):
 if sha(p)!=h:raise ValueError(f'wrong actual input or output: {p.name} {sha(p)}')
def load(name,p,h):
 need(p,h);spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
def largest(m):
 l,n=ndi.label(m);c=np.bincount(l.ravel());c[0]=0;return l==np.argmax(c)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--actual-render-png',type=Path,help='Optional exact original 3-arm 1860x2160 GLTFLoader capture; no raw render shipped. Used to independently replay binary/contour/iris audit.');args=ap.parse_args();r=args.repo.resolve();o=args.out.resolve()
 if o.exists()and any(o.iterdir()):raise ValueError('new/empty external output only')
 s=o/'native-face-template';src=o/'source';s.mkdir(parents=True,exist_ok=True);src.mkdir(exist_ok=True)
 m5=r/'tasks/manju/studies/continuous-aperture';need(m5/'registered-cameras.json','60d5d2c4dbe103c9e8dfaace09996901889bc390197bcac3e91c6de54a5bae11');need(m5/'coarse-guide.json','20820d7546a346643f60b218b426b6d8fc6c274a0a1257ad8f81c9756b234b40')
 for f in ['registered-cameras.json','coarse-guide.json']:shutil.copyfile(m5/f,o/f)
 cams=json.loads((o/'registered-cameras.json').read_text());video=r/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4';need(video,cams['sourceVideoSha256'])
 f40=json.loads((D/'hrnet-f040-camera.json').read_text());cap=cv2.VideoCapture(str(video))
 for f in [0,40,42,86,176,210]:
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,p=cap.read()
  if not ok:raise ValueError('actual source frame missing')
  a=Image.fromarray(cv2.cvtColor(p,cv2.COLOR_BGR2RGB)).crop((60,40,680,760)).resize((310,360),Image.Resampling.LANCZOS)
  p=s/'source-f040.png'if f==40 else src/f'crop-f{f:03d}.png';a.save(p)
  need(p,f40['sourceCropSHA256']if f==40 else cams['frames'][str(f)]['rgbCropSha256'])
  if f!=40:
   rgb=np.asarray(a).astype(int);bg=np.median(np.concatenate([rgb[:10].reshape(-1,3),rgb[:,:5].reshape(-1,3)]),0)
   whole=largest(np.abs(rgb-bg).max(2)>10);whole=largest(ndi.binary_fill_holes(ndi.binary_closing(whole,iterations=1)))
   p=src/f'whole-f{f:03d}.png';Image.fromarray(whole.astype('uint8')*255).save(p);need(p,cams['frames'][str(f)]['wholeMaskSha256'])
 cap.release()
 load('strict_crossing_gate',r/'base/qa/strict_crossing_gate.py','21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8')
 load('planar_surface_cut',r/'tasks/willow/studies/semantic-face-patch/planar_surface_cut.py','a01db9384fccc52a8db23e40d8b1b50587bf7095f1ba55006697987da4d7dbb6')
 for f in ['build-front.py','front-apertures.py','pack-front.py','fit-landmarks.py','fit-actual-audit.py','hrnet-f040-camera.json','hrnet-held-manual.json','hrnet-manual-train.json','fit-view.mjs','fit-view.html','fit-render.sh','make-fit-board.py']:shutil.copyfile(D/f,s/f)
 shutil.copyfile(D/'capture.mjs',o/'capture.mjs')
 argv0=sys.argv
 def run(f,*argv):
  sys.argv=[str(s/f),*argv];runpy.run_path(str(s/f),run_name='__main__')
 try:
  run('build-front.py');run('front-apertures.py');run('pack-front.py');need(s/'native-face.glb','e94ab2aad689e4e4ae63796dcac0ce2d1844ec66a5b4e053e40eda9fb33601dc')
  run('fit-landmarks.py');need(s/'hrnet-fit-receipt.json',sha(D/'hrnet-fit-receipt.json'))
  for ar,h in [('manual','8f09e4e70e3d71df0a03baee2df513a3e40a7a896357e7d91e86f94d8684d0e7'),('hrnet','cc2ccf6c981214525cf6082a7f9576e4f4d0369e1fb5620ba0dafa841d243ed4')]:
   run('front-apertures.py','--fit',ar);run('pack-front.py','--fit',ar);need(s/f'fit-{ar}-native-face.glb',h)
  if args.actual_render_png:
   need(args.actual_render_png,'8bbdcaaae32ae962b539a5b77f64598e482713c894473ef7f5b6b91524b7b103')
   shutil.copyfile(args.actual_render_png,s/'actual-fit-3arms.png');run('fit-actual-audit.py');need(s/'fit-actual-audit.json',sha(D/'fit-actual-audit.json'))
 finally:sys.argv=argv0
 print('Actual frozen three GLBs and observation fit reproduced byte-for-byte. Art remains rejected.')
if __name__=='__main__':main()
