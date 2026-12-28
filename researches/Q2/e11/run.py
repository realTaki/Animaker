"""Fresh private Q2/e11 replay. No held reads until the original driver freezes candidates."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(p,h):
 if sha(p)!=h:raise ValueError(f'Frozen input digest mismatch: {p.name}')
def main():
 p=argparse.ArgumentParser();p.add_argument('--workdir',required=True,type=Path);p.add_argument('--hjt-subset',required=True,type=Path);p.add_argument('--manju-video',required=True,type=Path);p.add_argument('--manju-camera',required=True,type=Path);p.add_argument('--strict-gate',required=True,type=Path);p.add_argument('--normal',type=Path,default=ROOT/'inputs'/'generated-normal-f044.png');p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
 for key,h in [('hjt_subset','e3e750f228bedfb8e1bbde460fa3cd13a10ab8801cfc215329dacab875b784e6'),('manju_video','3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6'),('manju_camera','79f7b5f401a69050aa9de76d817c7487e49ffae7f5b8133041b1eb39ae76ee24'),('strict_gate','4204fede715e5206901397319e660751fbf72c2168a40cf807ad2c4418ff2a9c'),('normal','44cbf75249505ebc2e5907d1bc9696d69a30b767e8384d8ea490cc821927493f')]:
  f=getattr(a,key).resolve();check(f,h);setattr(a,key,f)
 work=a.workdir.resolve();work.mkdir(parents=True,exist_ok=False)
 for f in (ROOT/'code').iterdir():shutil.copy2(f,work/f.name)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 def call(file,*args):subprocess.run([sys.executable,str(work/file),*map(str,args)],cwd=work,env=env,check=True)
 source=work/'manju'/'source';source.mkdir(parents=True)
 use=[16,38,44,56,66,176,188,195,204,210]
 filt='select='+ '+'.join(f'eq(n\\,{k})' for k in use)+',scale=360:640'
 subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(a.manju_video),'-vf',filt,'-vsync','vfr',str(source/'frame-%02d.png')],check=True)
 for j,k in enumerate(use,1):(source/f'frame-{j:02d}.png').rename(source/f'f{k:03d}.png')
 ref=json.load(open(ROOT/'results'/'manju-result.json'))['sourceImageSHA256']
 for k,h in ref.items():check(source/f'f{int(k):03d}.png',h)
 from PIL import Image
 Image.open(source/'f044.png').crop((70,205,166,301)).resize((384,384),Image.Resampling.LANCZOS).save(work/'manju'/'normal-request-f044.png')
 check(work/'manju'/'normal-request-f044.png','84da0bd842f7039623ef20ebf1a0ee03197ff05c5be7ebb5e4fe617896fe46f6')
 print('Exact external input and all authored source crop checks passed:',work,flush=True)
 if a.prepare_only:return
 # Source-only actual acquisition; original held evaluator verifies all original joint frozen file hashes.
 call('prepare.py','--source',a.hjt_subset,'--phase','train')
 call('fit.py')
 call('prepare.py','--source',a.hjt_subset,'--phase','held')
 call('evaluate.py','--strict-gate',a.strict_gate)
 call('manju-fit.py','--camera',a.manju_camera,'--source-dir',source,'--phase','fit')
 call('manju-fit.py','--camera',a.manju_camera,'--source-dir',source,'--phase','eval','--strict-gate',a.strict_gate)
 call('make-manjureader.py','--camera',a.manju_camera,'--source-dir',source)
 # The historical normal driver asserts exact original freeze digest, whose wall-time JSON is historical.
 # For clean replay additionally assert actual B arrays/numerical values and freeze files match historical
 # candidates before normal integration; timing-dependent candidate fit receipts cause a different freeze.
 # The portable adapter changes ONLY this historical whole-file guard, not numerical code.
 hist=json.load(open(ROOT/'results'/'normal-result.json'))
 check(work/'manju'/'B-private.npz',hist['candidateInputSHA256'])
 fr=json.load(open(work/'manju'/'freeze.json'))
 assert all(sha(work/k)==v for k,v in fr['files'].items())
 # check the new joint freeze in place of time-dependent original digest, preserve exact original source separately
 orig=(work/'normal-integrate.py').read_text();needle='82690607e4c1891c0e45254fcda8d6633d19ce0500fdb8722508d4a79efa3268';assert orig.count(needle)==1
 path=work/'normal-integrate-replay.py';path.write_text(orig.replace(needle,sha(work/'manju'/'freeze.json')))
 call(path.name,'--normal',a.normal,'--camera',a.manju_camera,'--source-dir',source,'--strict-gate',a.strict_gate)
 # Numerical gate readback, independently of wall-time fields.
 for orig,new,keys in [
  ('hjt-result.json','evaluation/result.json',['gates','overallNumeric']),
  ('manju-result.json','manju/result.json',['gates']),
  ('normal-result.json','normal/result.json',['gates','overallNumeric','candidateSHA256','actualGLBSHA256'])]:
  x=json.load(open(ROOT/'results'/orig));y=json.load(open(work/new));assert all(x[k]==y[k] for k in keys),(orig,'gate mismatch')
 print('Replay completed. Compare actual scalar rows and geometry in output; wall-time receipts are run-specific.',flush=True)
if __name__=='__main__':main()
