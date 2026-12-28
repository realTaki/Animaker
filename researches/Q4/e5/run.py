"""Fresh external private exact R194 retopology replay; never write models in repo."""
import argparse,hashlib,json,os,subprocess,sys,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--cage',type=Path,required=True);ap.add_argument('--strict-gate',type=Path,required=True);ap.add_argument('--workdir',type=Path,required=True);ap.add_argument('--blender',type=Path,default=Path('/usr/bin/blender'));ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--native-render',action='store_true');ap.add_argument('--exploratory-contacts',action='store_true');a=ap.parse_args()
 a.source=a.source.resolve();a.cage=a.cage.resolve();a.strict_gate=a.strict_gate.resolve();w=a.workdir.resolve()
 for p,h in [(a.source,'e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775'),(a.cage,'00778d8994c5ae32021b5f31111ce278234945dc72e6c8760c44b923a45e21a3'),(a.strict_gate,'67459475126b63a0faef380e3437f00b0dd67541a7db2b31f9f82c8d0e06f36a')]:assert sha(p)==h,p.name
 w.mkdir(parents=True,exist_ok=False)
 for p in (R/'code').iterdir():
  if p.is_file():shutil.copy2(p,w/p.name)
  # Nested code/hybrid is consumed by run_hybrid.py only.
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def py(file,*args):subprocess.run([sys.executable,str(w/file),*map(str,args)],cwd=w,env=env,check=True)
 def bl(file,*args):subprocess.run([str(a.blender),'-b','-t','1','--python-exit-code','2','--python',str(w/file),'--',*map(str,args)],cwd=w,env=env,check=True)
 py('glb_io.py','--source',a.source,'--cage',a.cage)
 assert sha(w/'source'/'source-receipt.json')==sha(R/'receipts'/'source-receipt.json')
 if a.prepare_only:print('Exact source topology, semantic rings and source attributes verified. No fit.');return
 bl('reduce_blender.py')
 py('transfer_export.py','--source',a.source,'--cage',a.cage)
 old=json.load(open(R/'receipts'/'candidate-freeze.json'))
 for k in ['A','B']:assert sha(w/'candidate'/f'{k}-actual.glb')==old['arms'][k]['sha256'],'actual native candidate differs'
 bl('metrics_blender.py','--source',a.source,'--cage',a.cage)
 py('physical.py','--source',a.source,'--strict-gate',a.strict_gate)
 def strip(x):
  if isinstance(x,dict):return {k:strip(v) for k,v in x.items() if k not in ('secs','seconds','totalSeconds','freezeSHA256')}
  if isinstance(x,list):return [strip(v) for v in x]
  return x
 for name in ('bvh-result.json','physical-result.json'):
  assert strip(json.load(open(R/'results'/name)))==strip(json.load(open(w/'evaluation'/name))),name
 py('render_clay.py','--source',a.source)
 if a.native_render:
  nout=w/'evaluation'/'native-render-exposure'
  for ix in range(1,7):
   log=w/'evaluation'/f'native-replay-attempt-{ix}.log'
   with open(log,'w') as h:r=subprocess.run([str(a.blender),'-b','-t','2','--python-exit-code','2','--python',str(w/'render_native_common.py'),'--',str(a.source)],cwd=w,env=env,stdout=h,stderr=subprocess.STDOUT)
   if 'PRECHECK_SKIP_NO_IMPORT' in log.read_text():continue
   if r.returncode:raise RuntimeError('Native import/render failed after compatible preflight; no candidate reroll')
   break
  else:raise RuntimeError('No compatible Blender import ordering after six precheck-only starts; geometry replay complete')
  for k in ('source','A','B'):
   rec=json.load(open(nout/f'{k}-receipt.json'));assert len(rec['views'])==6 and all(sha(nout/v['file'])==v['sha256'] for v in rec['views'])
  py('summarize.py');py('reader_board.py')
  print('New native pictures require human scope review. Historical author judgement is not fresh approval.')
 if a.exploratory_contacts:py('exploratory_contacts.py','--source',a.source,'--strict-gate',a.strict_gate)
 print('Verified exact stored native candidates and sampled geometry/field metrics. Wall-time/render hashes may differ.')
if __name__=='__main__':main()
