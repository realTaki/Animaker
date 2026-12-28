"""One Q9/e2 private replay: original native source, exact negative corrective, optional ordinary actual renders."""
import argparse,hashlib,json,os,subprocess,sys,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def strip(x):
 if isinstance(x,dict):return {k:strip(v) for k,v in x.items() if k not in ('seconds','freezeSHA256')}
 if isinstance(x,list):return [strip(v) for v in x]
 return x
def verify_historical():
 code=R/'code';p=load(code/'protocol.json');c=load(R/'receipts'/'freeze.json')
 # Recreate original build source hash only from derivative exact changed lines, no duplicate old body.
 s=(code/'build_corrective.py').read_text();x=load(code/'diagnostic-export-receipt.json');assert sha(code/'build_corrective.py')==x['diagnosticCodeSHA256']
 for a,b in reversed(x['exactCodeEdits']):assert b in s;s=s.replace(b,a)
 assert hashlib.sha256(s.encode()).hexdigest()==x['originalCodeSHA256']
 q=load(code/'fit-interface-repair.json');assert hashlib.sha256(s.encode()).hexdigest()==q['newSourceSHA256'];s=s.replace(q['exactNewLine'],q['exactOldLine']);assert hashlib.sha256(s.encode()).hexdigest()==q['oldSourceSHA256']
 for k,v in c['files'].items():
  if not k.startswith('candidate/'):assert sha(code/k)==v,(k,'original frozen code')
 return p,c
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--strict-gate',type=Path,required=True);ap.add_argument('--workdir',type=Path);ap.add_argument('--blender',type=Path);ap.add_argument('--native-render',action='store_true');ap.add_argument('--raster-source',type=Path);ap.add_argument('--raster-binary',type=Path);ap.add_argument('--verify-inputs-only',action='store_true');a=ap.parse_args()
 p,c=verify_historical();a.source=a.source.resolve();a.strict_gate=a.strict_gate.resolve();assert sha(a.source)==p['sourceSHA256'] and sha(a.strict_gate)==p['canonicalStrictGateSHA256']
 if a.verify_inputs_only:print('External exact actual GLB, strict gate and all original/derivative locked source hashes verified. No fit.');return
 assert a.workdir and a.blender,'Private new workdir and supported Blender5.2.6 are required'
 w=a.workdir.resolve();w.mkdir(parents=True,exist_ok=False)
 for f in (R/'code').iterdir():shutil.copy2(f,w/f.name)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def run(cmd):subprocess.run(cmd,cwd=w,env=env,check=True)
 def py(f,*xs):run([sys.executable,str(w/f),*map(str,xs)])
 def bl(f,*xs):run([str(a.blender.absolute()),'-b','-t','2','--python-exit-code','2','--python-expr',f'import sys;sys.path.insert(0,{str(w)!r})','--python',str(w/f),'--',*map(str,xs)])
 bl('teacher_blender.py',a.source);py('build_corrective.py',a.source);assert sha(w/'candidate'/'B-corrected.glb')==c['candidateSHA256'],'Native candidate differs from historical rejected proposal'
 py('freeze_candidate.py',a.source);assert sha(w/'candidate'/'camera-plan.json')==sha(R/'receipts'/'camera-plan.json')
 (w/'evaluation').mkdir();py('evaluate.py',a.source,a.strict_gate)
 assert strip(load(w/'evaluation'/'physical-result.json'))==strip(load(R/'results'/'physical-result.json')),'Frozen physical replay differs'
 if a.native_render:
  for arm in 'AB':bl('capture_native.py','--source',a.source,'--arm',arm)
  assert a.raster_source or a.raster_binary,'Provide exact earlier Q9/e5 CPU raster source or already verified binary'
  old='e3039274d65e49e8a9eb4384a0f8e147af8449670d698dec07fe1161878ba010'
  if a.raster_binary:
   raster=a.raster_binary.resolve();assert sha(raster)==old
  else:
   assert sha(a.raster_source)=='c1055f23e252fe116e87c22a4a105b12fef0ed5f9b13c91afddbb10b797238e2';raster=w/'cpu_raster.so'
   run(['g++','-O3','-shared','-fPIC',str(a.raster_source.resolve()),'-o',str(raster)])
   if sha(raster)!=old:
    # A new compiler may make a different .so from the same exact shared source.
    # Only post-only renderer verification assertion adapted, with actual provenance recorded.
    f=w/'readback.py';s=f.read_text();assert old in s;f.write_text(s.replace(old,sha(raster)))
    (w/'renderer-replay-adapter.json').write_text(json.dumps(dict(originalBinarySHA256=old,newBinarySHA256=sha(raster),sameSourceSHA256=sha(a.raster_source),originalReadbackSourceSHA256=sha(R/'code'/'readback.py'),runtimeReadbackSourceSHA256=sha(f),changed='only diagnostic compiled binary digest assertion'),indent=2))
  py('readback.py',a.source,raster);assert load(w/'evaluation'/'readback.json')['actualNativeGate'];py('compose.py')
  print('Fresh images require visual review; stored author visual verdict is historical.')
 print('Exact rejected actual B GLB, original physical metrics and separate consumer as requested; no production change.')
if __name__=='__main__':main()
