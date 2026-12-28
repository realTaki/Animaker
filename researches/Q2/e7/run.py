"""One actual source-only Q2/e7 runner. Exact external source assets and existing stock runtime required."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,time
R=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(f):return json.loads(Path(f).read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--video',type=Path,required=True);ap.add_argument('--strict-gate',type=Path,required=True);ap.add_argument('--node-modules',type=Path,required=True);ap.add_argument('--workdir',type=Path);ap.add_argument('--verify-inputs-only',action='store_true');a=ap.parse_args()
 p=load(R/'code'/'protocol.json');fr=load(R/'receipts'/'freeze.json');fit=load(R/'receipts'/'fit-receipt.json');hist=load(R/'results'/'result.json');fix=load(R/'receipts'/'consumer-attribute-fix-result.json')
 for k,v in fr['files'].items():
  if k.startswith('candidate/')or k.startswith('train/')or k=='viewer.js':continue
  assert sha(R/'code'/k)==v,k
 assert sha(a.source)==p['nativeGlbSha256'] and sha(a.video)==p['sourceVideoSha256'] and sha(a.strict_gate)=='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8'
 assert (a.node_modules/'.bin'/'esbuild').is_file() and (a.node_modules/'three'/'package.json').is_file()
 assert sha(R/'receipts'/'fit-receipt.json')==fr['files']['candidate/fit-receipt.json'] and sha(R/'receipts'/'stock-receipt.json')==fr['files']['train/stock-receipt.json'] and sha(R/'results'/'result.json')==fix['originalResultSHA256']
 assert sha(R/'results'/'actual-comparison.jpg')==load(R/'receipts'/'defect-projection-receipt.json')['boardSHA256']
 print('Exact source GLB, original authorized source video, strict gate, frozen code/receipts verified. Generated JS rebuilt only for full run.',flush=True)
 if a.verify_inputs_only:return
 assert a.workdir and not a.workdir.exists();w=a.workdir.resolve();w.mkdir(parents=True)
 for f in (R/'code').iterdir():shutil.copy2(f,w/f.name)
 (w/'node_modules').symlink_to(a.node_modules.resolve(),target_is_directory=True);env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def run(cmd):subprocess.run(cmd,cwd=w,env=env,check=True)
 def py(f,*args):run([sys.executable,str(w/f),*map(str,args)])
 source=a.source.resolve();video=a.video.resolve();gate=a.strict_gate.resolve();native=p['nativeGlbSha256'];candidate=fit['candidateSHA256']
 run([str(w/'node_modules'/'.bin'/'esbuild'),'viewer.ts','--bundle','--format=iife','--outfile=viewer.js']);assert sha(w/'viewer.js')==fr['files']['viewer.js'],'Pinned JS runtime differs'
 run([sys.executable,'-c',f"from common import *; q=extract(Path({str(video)!r}),D/'train',[0,50,80]); assert q==P['observation']['trainRasterSHA256']"])
 py('build_page.py','--source',source,'--mode','train','--out',w/'train-page.html')
 run([str(w/'capture.sh'),'train-page.html','train/actual-stock.png','train/stock-receipt.json','840','700',native])
 assert sha(w/'train/actual-stock.png')==fr['files']['train/actual-stock.png'] and sha(w/'train/stock-receipt.json')==fr['files']['train/stock-receipt.json'],'Actual stock training pixels/runtime differ; this is not the exact historical fit.'
 py('fit.py','--source',source);assert sha(w/'candidate/C-yaw-native.glb')==candidate and sha(w/'candidate/paint-frames-private.json')==fit['paintSHA256']
 files=fr['files'];frozen=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),files={k:sha(w/k)for k in files});(w/'candidate/freeze.json').write_text(json.dumps(frozen,indent=2)+'\n')
 run([sys.executable,'-c',f"from common import *; q=extract(Path({str(video)!r}),D/'held',P['trueSourceCamera']['heldFrames']); assert q=={load(R/'receipts'/'held-input-receipt.json')['crops']!r}"])
 (w/'evaluation').mkdir()
 for mode,H,W in [('held',2100,1960),('blink',2100,1400)]:
  name='stock'if mode=='held'else'blink'
  py('build_page.py','--source',source,'--mode',mode,'--candidate',w/'candidate/C-yaw-native.glb','--paint',w/'candidate/paint-frames-private.json','--out',w/f'{mode}-page.html')
  run([str(w/'capture.sh'),f'{mode}-page.html',f'evaluation/actual-{name}.png',f'evaluation/{name}-receipt.json',str(W),str(H),native,candidate])
 py('evaluate.py','--source',source,'--strict-gate',gate);now=load(w/'evaluation/result.json')
 assert now['actualNumericGates']==hist['actualNumericGates'] and now['heldAggregate']==hist['heldAggregate'] and now['stockRows']==hist['stockRows'] and now['blink']==hist['blink']
 # Post-only exact B carrier color compatibility correction, original candidate/data/ID renderer untouched.
 q=load(w/'consumer-attribute-fix.json');s=(w/'viewer.ts').read_text();assert s.count(q['old'])==1 and hashlib.sha256(s.encode()).hexdigest()==q['originalSourceSHA256'];new=s.replace(q['old'],q['new']);assert hashlib.sha256(new.encode()).hexdigest()==q['derivativeSourceSHA256'];(w/'viewer-attribute-fix.ts').write_text(new)
 run([str(w/'node_modules'/'.bin'/'esbuild'),'viewer-attribute-fix.ts','--bundle','--format=iife','--outfile=viewer-attribute-fix.js'])
 s=(w/'viewer.js').read_text();new=(w/'viewer-attribute-fix.js').read_text()
 for mode,H,W in [('held',2100,1960),('blink',2100,1400)]:
  name='stock'if mode=='held'else'blink';x=(w/f'{mode}-page.html').read_text();assert x.count(s)==1;(w/f'{mode}-attribute-fix-page.html').write_text(x.replace(s,new))
  run([str(w/'capture.sh'),f'{mode}-attribute-fix-page.html',f'evaluation/actual-{name}-attribute-fix.png',f'evaluation/{name}-attribute-fix-receipt.json',str(W),str(H),native,candidate])
 q['originalResultSHA256']=sha(w/'evaluation/result.json');(w/'consumer-attribute-fix.json').write_text(json.dumps(q,indent=2)+'\n')
 py('verify_attribute_fix.py');py('compose.py','--source',source,'--strict-gate',gate)
 print('Historical measured numeric negative matched; fresh visual review required. Original exact source unchanged.')
if __name__=='__main__':main()
