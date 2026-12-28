"""Portable source-only replay for complete native Manju head. Reuse actual
frozen unfit Q2/e8 native output and existing canonical shared geometry checks.
No original/derived mesh or source RGB stored in this package."""
from pathlib import Path
import os,sys,argparse,hashlib,runpy,importlib.util,shutil,json
import numpy as np,cv2
from PIL import Image
from scipy import ndimage as ndi
D=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def need(p,h):
 if sha(p)!=h:raise ValueError('wrong frozen data '+p.name+' '+sha(p))
def load(name,p,h):
 need(p,h);spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
def largest(a):
 l,n=ndi.label(a);c=np.bincount(l.ravel());c[0]=0;return l==np.argmax(c)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--prior-native',type=Path,required=True,help='Directory native-face-template of exact canonical Q2/e8 source replay output');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 root=a.repo.resolve();prior=a.prior_native.resolve();o=a.out.resolve()
 if o.exists()and any(o.iterdir()):raise ValueError('Use new external empty output directory')
 n=o/'native-face-template';s=n/'complete-head';s.mkdir(parents=True,exist_ok=True);(o/'source').mkdir(exist_ok=True)
 for f,h in {'front.npz':'ccec1686bc485a2165faa50363ac08ba8ffd6ddc156dd35b93a733619147fc80','aperture.npz':'ea53ef84402521bbaa45a1f237caab26ead1deebe5c5521aa2d923093168e20e','front-receipt.json':'60668b4cc37066a8eee8a213afbcea5c7e0d7481bf3f4921178c233285d0c1f2','native-face.glb':'e94ab2aad689e4e4ae63796dcac0ce2d1844ec66a5b4e053e40eda9fb33601dc'}.items():
  need(prior/f,h);shutil.copyfile(prior/f,n/f)
 m5=root/'tasks/manju/studies/continuous-aperture';need(m5/'registered-cameras.json','60d5d2c4dbe103c9e8dfaace09996901889bc390197bcac3e91c6de54a5bae11');shutil.copyfile(m5/'registered-cameras.json',o/'registered-cameras.json')
 need(D/'extra-cameras.json','5df5322301f99ac4047875d4e02f2e7512b85a816b0d62d2683b012caed13466');shutil.copyfile(D/'extra-cameras.json',s/'extra-cameras.json')
 cameras=json.loads((o/'registered-cameras.json').read_text());cs=cameras['frames'];cs.update(json.loads((s/'extra-cameras.json').read_text())['frames'])
 v=root/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4';need(v,cameras['sourceVideoSha256']);cap=cv2.VideoCapture(str(v))
 for f in [0,45,86,115,138,176]:
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read();assert ok
  im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).crop((60,40,680,760)).resize((310,360),Image.Resampling.LANCZOS);p=s/f'source-f{f:03d}.png'if f in(45,115)else o/'source'/f'crop-f{f:03d}.png';im.save(p);need(p,cs[str(f)]['rgbCropSha256'])
  rgb=np.asarray(im).astype(int);bg=np.median(np.concatenate([rgb[:10].reshape(-1,3),rgb[:,:5].reshape(-1,3)]),0);m=largest(np.abs(rgb-bg).max(2)>10);m=largest(ndi.binary_fill_holes(ndi.binary_closing(m,iterations=1)));p=s/f'whole-f{f:03d}.png'if f in(45,115)else o/'source'/f'whole-f{f:03d}.png';Image.fromarray(np.uint8(m)*255).save(p);need(p,cs[str(f)]['wholeMaskSha256'])
 cap.release()
 load('strict_crossing_gate',root/'base/qa/strict_crossing_gate.py','21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8')
 load('planar_surface_cut',root/'tasks/willow/studies/semantic-face-patch/planar_surface_cut.py','a01db9384fccc52a8db23e40d8b1b50587bf7095f1ba55006697987da4d7dbb6')
 for f in ['build-rear.py','build-neck.py','build-ears.py','pack-complete.py','actual-complete-audit.py','complete-view.mjs','complete-view.html','render.sh','make-complete-board.py','variant-evidence.py','seam-clay-audit.py']:shutil.copyfile(D/f,s/f)
 shutil.copyfile(D/'capture.mjs',o/'capture.mjs')
 oldenv={k:os.environ.get(k)for k in ['ANIMA_COMPLETE_DIR','ANIMA_CRANIAL_REPAIR','ANIMA_REAR_CURVATURE']};oldargv=sys.argv
 def run(f):
  sys.argv=[str(s/f)];runpy.run_path(str(s/f),run_name='__main__')
 try:
  for name,h in [('v1','8d9957ce03edf640d9bb1710db419f02e19fcb39479c89d936fb59fa70585992'),('cranial2','326151a919e8412eed009ba88cdd65a43f1b4631b5b14d09b3297446c3a4aac2'),('rear3','8b5215bf51d5339b953f0c3cfb18967c289df828c81cb9e21ef8aa1dae9835fe')]:
   dest=s if name=='v1'else s/name;dest.mkdir(exist_ok=True);os.environ['ANIMA_COMPLETE_DIR']=str(dest)
   for k in ['ANIMA_CRANIAL_REPAIR','ANIMA_REAR_CURVATURE']:os.environ.pop(k,None)
   if name=='cranial2':os.environ['ANIMA_CRANIAL_REPAIR']='1'
   if name=='rear3':os.environ['ANIMA_REAR_CURVATURE']='1'
   for f in ['build-rear.py','build-neck.py','build-ears.py','pack-complete.py']:run(f)
   need(dest/'native-complete-head.glb',h)
  run('actual-complete-audit.py')
  for name in ['v1','cranial2','rear3']:
   dest=s if name=='v1'else s/name
   need(dest/'actual-complete-audit.json',sha(D/name/'actual-complete-audit.json'))
 finally:
  sys.argv=oldargv
  for k,v in oldenv.items():
   if v is None:os.environ.pop(k,None)
   else:os.environ[k]=v
 print('Exact actual three standard GLBs and direct physical binary audits reproduced. R3 is a provisional static completion, not an art release.')
if __name__=='__main__':main()
