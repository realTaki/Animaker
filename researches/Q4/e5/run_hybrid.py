"""Replay the frozen C extension of existing exact A/B work, owner-controlled private output."""
import argparse,hashlib,json,os,subprocess,sys,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def strip(x):
 if isinstance(x,dict):return {k:strip(v) for k,v in x.items() if k not in ('secs','seconds','totalSeconds','wallSeconds','freezeSHA256')}
 if isinstance(x,list):return [strip(v) for v in x]
 return x
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--cage',type=Path,required=True);p.add_argument('--strict-gate',type=Path,required=True);p.add_argument('--ab-workdir',type=Path,required=True);p.add_argument('--blender',type=Path,default=Path('/usr/bin/blender'));p.add_argument('--native-render',action='store_true');p.add_argument('--modern-blender',type=Path);p.add_argument('--verify-inputs-only',action='store_true');a=p.parse_args()
 w=a.ab_workdir.resolve();a.source=a.source.resolve();a.cage=a.cage.resolve();a.strict_gate=a.strict_gate.resolve()
 prereg=load(R/'code'/'hybrid'/'protocol.json');original=load(R/'receipts'/'hybrid'/'freeze.json')
 ab=load(w/'candidate'/'freeze.json')
 assert all(sha(w/k)==v for k,v in ab['files'].items())
 for p,h in [(a.source,prereg['sourceSHA256']),(a.cage,original['cageSHA256']),(a.strict_gate,'67459475126b63a0faef380e3437f00b0dd67541a7db2b31f9f82c8d0e06f36a')]:assert sha(p)==h,p.name
 for k in 'AB':
  expected={'A':'1e38c85c3792d65ca56e0bbaf2e882ac9add7ad2e2bec4abe82685a24895629c','B':'473bc596d63a35747d99257f8587a9ef3de4865babfb8746cda26455fc2823cc'}[k];assert sha(w/'candidate'/f'{k}-actual.glb')==ab['arms'][k]['sha256']==expected
 assert sha(w/'source'/'source-receipt.json')=='53009a3467d887dabb4b29d5ce0dae5f7d786800ca3da37955ec795882f3d571'
 for name in ('bvh-result.json','physical-result.json'):assert load(w/'evaluation'/name)['freezeSHA256']==sha(w/'candidate'/'freeze.json')
 cdir=R/'code'/'hybrid'
 for name in ('prereg-qem.sha256','prereg.sha256','modern-prereg.sha256'):
  for line in (cdir/name).read_text().splitlines():
   h,rel=line.split(None,1);assert sha(cdir/Path(rel).name)==h,rel
 if a.verify_inputs_only:print('Exact historical or fresh identical A/B assets and all C source protocol hashes verified. No fit.');return
 h=w/'hybrid';h.mkdir(exist_ok=False);(h/'evaluation').mkdir()
 for f in cdir.iterdir():
  if f.is_file():shutil.copy2(f,h/f.name)
 # Adapt only historical AB receipt identity, not method or any numerical input. A fresh A/B freeze can have different timing.
 actual_ab=sha(w/'candidate'/'freeze.json');ifchanged=actual_ab!=prereg['originalABFreezeSHA256']
 if ifchanged:
  prereg['originalABFreezeSHA256']=actual_ab;(h/'protocol.json').write_text(json.dumps(prereg,indent=1))
  (h/'replay-adapter.json').write_text(json.dumps(dict(originalProtocolSHA256=sha(cdir/'protocol.json'),runtimeProtocolSHA256=sha(h/'protocol.json'),changedField='originalABFreezeSHA256',actualABFreezeSHA256=actual_ab,sameCandidateBytes=True),indent=2))
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def run(cmd):subprocess.run(cmd,cwd=w,env=env,check=True)
 def py(n,*xs):run([sys.executable,str(h/n),*map(str,xs)])
 def bl(n,*xs):run([str(a.blender),'-b','-t','1','--python-exit-code','2','--python',str(h/n),'--',*map(str,xs)])
 py('hybrid_qem.py','--cage',a.cage);bl('transfer_map.py');py('export_C.py','--source',a.source,'--cage',a.cage)
 assert sha(h/'C-actual.glb')==original['arm']['sha256'],'C native GLB differs'
 bl('metrics_C.py','--source',a.source,'--cage',a.cage);py('physical_C.py','--source',a.source,'--strict-gate',a.strict_gate);py('seam.py')
 for name in ('bvh-result.json','physical-result.json','shared-seam-result.json'):assert strip(load(R/'results'/'hybrid'/name))==strip(load(h/'evaluation'/name)),name
 if a.native_render:
  # Exact historical A/B consumer frames required from prior run.py --native-render for one updated board.
  nout=w/'evaluation'/'native-render-exposure';assert (w/'evaluation'/'result.json').exists() and all((nout/f'{k}-receipt.json').exists() for k in ('source','A','B'))
  for ix in range(1,7):
   log=h/'evaluation'/f'native-replay-{ix}.log'
   with open(log,'w') as out:r=subprocess.run([str(a.blender),'-b','-t','2','--python-exit-code','2','--python',str(h/'render_C_native.py'),'--',str(a.source)],cwd=w,env=env,stdout=out,stderr=subprocess.STDOUT)
   if 'PRECHECK_SKIP_NO_IMPORT' in log.read_text():continue
   if r.returncode:raise RuntimeError('Compatible native renderer failed; no reroll')
   break
  else:raise RuntimeError('Six precheck skips; numerical C replay complete')
  py('reader_C.py');print('New actual rendered board requires fresh visual review.')
 if a.modern_blender:
  run([str(a.modern_blender),'-b','-t','2','--python-exit-code','2','--python',str(h/'modern-consumer.py'),'--','--source',str(a.source)])
  # Modern receipt includes same actual counts against legacy, so A/B/C must have rendered.
  if a.native_render:py('modern_reader.py')
 print('Exact C GLB and sampled metric receipts verified, optional native consumer separate.')
if __name__=='__main__':main()
