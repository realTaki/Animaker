"""Actual original earlier Q3/e1 stage orchestration; called by current run.py.
These historical stages use the existing exact extracted Keqing source; no new source/art bundled.
"""
from pathlib import Path
import hashlib,json,sys,subprocess,shutil
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def actual_run(name,d,env,blender):
 d=Path(d)
 def call(*args):print('+',*[str(x)for x in args],flush=True);subprocess.run([str(x)for x in args],cwd=d,env=env,check=True)
 def py(f,*args):call(sys.executable,d/f,*args)
 def freeze(data,path):
  assert not list((d/'evaluation').iterdir())
  data['replayFreeze']=True;data['trainHashes']={str(p.relative_to(d)):sha(p)for p in sorted((d/'train').glob('*'))if p.is_file()}
  path.write_text(json.dumps(data,indent=1))
 # Current outer runner creates train/candidate/evaluation/preflight/annotation; add private source-derived working outputs.
 (d/'private').mkdir(exist_ok=False)
 if name=='visual-hull':
  cand=d/'candidates';cand.mkdir(exist_ok=False)
  py('raster.py',d.parent/'private-tail-source.npz',d/'train')
  py('fit.py',d/'train',cand);call(blender,'-b','-t','2','--python',d/'decimate.py','--',cand)
  freeze({k:sha(cand/f'{k}-final.npz')for k in 'AB'},cand/'frozen.json')
  py('evaluate.py',d.parent/'private-tail-source.npz')
 elif name=='smooth-distal':
  py('prepare.py');py('fit.py');p=d/'candidate'
  freeze({'candidate':sha(p/'final.npz'),'controls':sha(p/'final-controls.json')},p/'frozen.json')
  py('evaluate.py')
 elif name in ['known-light','rich-section']:
  # Original identical known-light observer exists only once in repo. Preserve its __file__ path in private execution.
  if name=='rich-section':
   f=d.parent/'q3-camber-real-v1/observe.py';assert sha(f)=='794a74e82e476538edb58be8602d2c7c45e0ae2a03ec59b557344b1e3d5e9bf0'
   shutil.copyfile(f,d/'observe.py')
  py('prepare.py');py('observe.py');p=d/'candidate';cue=json.loads((p/'cue-report.json').read_text());assert cue['passed'],'Actual source cue quality gate did not pass'
  arms=['A','B']if name=='known-light'else ['A0','R0','A1','R1'];results={'arms':arms,'cueGate':True,'cueInputSHA':sha(p/'image-cues.npz')}
  initial=None
  for arm in arms:
   py('fit.py',arm)
   results[arm]={'mesh':sha(p/f'{arm}-final.npz'),'controls':sha(p/f'{arm}-final-controls.json')}
   x=np.load(p/f'{arm}-initial.npz')
   if initial is None:initial={k:x[k].copy()for k in x.files}
   else:assert set(x.files)==set(initial) and all(np.array_equal(x[k],initial[k])for k in x.files),'mismatched compared initial geometry'
   # Freeze each arm before the next fitting arm begins.
   (p/f'{arm}-replay-frozen.json').write_text(json.dumps(results[arm],indent=1))
  results['initialMeshesBitExact']=True;freeze(results,p/'frozen.json');py('evaluate.py')
 else:raise ValueError(name)
 return d/'evaluation/result.json'
