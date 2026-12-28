#!/usr/bin/env python3
"""Replay original real Q3/e1 experiments in a fresh private OUTSIDE-repository directory."""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,subprocess,sys,time,importlib.util
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
RECEIPTS=HERE/'receipts'
STUDIES={
 'cluster':('keqing','q3-cluster-real-v1'),
 'correspondence':('keqing','q3-correspondence-real-v1'),
 'oracle-ids':('keqing','q3-oracle-ids-real-v1'),
 'visible-ridges':('keqing','q3-visible-ridges-real-v1'),
 'adaptive':('ayaka','q3-adaptive-camera-real-v1'),
 'visible-selection':('ayaka','q3-visible-marker-selection-real-v1'),
 'targeted-side':('ayaka','q3-targeted-side-views-real-v1'),
 'two-pendant':('ayaka','q3-two-side-locks-real-feasibility-v1'),
 'visual-hull':('keqing','q3-real-v1'),
 'smooth-distal':('keqing','q3-smooth-real-v1'),
 'known-light':('keqing','q3-camber-real-v1'),
 'rich-section':('keqing','q3-rich-real-v1')}
EARLY={'visual-hull','smooth-distal','known-light','rich-section'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_digest(p):
 a=np.load(p);h=hashlib.sha256()
 for k in sorted(a.files):
  v=np.ascontiguousarray(a[k]);h.update(k.encode()+b'\0'+str(v.dtype).encode()+b'\0'+json.dumps(v.shape).encode()+b'\0'+v.tobytes())
 return h.hexdigest()
def run(cmd,cwd,env):
 print('+',*[str(x)for x in cmd],flush=True);subprocess.run([str(x)for x in cmd],cwd=cwd,check=True,env=env)
def verify_input(path,spec):
 if not path or not path.is_file():raise SystemExit(f'External user-acquired FBX required: {spec["filename"]} ({spec["catalogue"]})')
 if sha(path)!=spec['fbxSHA256']:raise SystemExit(f'Wrong external source SHA-256 for {spec["filename"]}.')
def source_prepare(asset,fbx,code,blender,spec,env):
 d=code/asset
 run([blender,'-b','-t','2','--python',code/'extract_source.py','--',fbx,d,asset],d,env)
 run([sys.executable,code/'prepare_hair.py',d,asset],d,env)
 if asset=='keqing':run([sys.executable,d/'cut_tail.py'],d,env)
 result={'geometryJSONSHA256':sha(d/'private-geometry.json'),'expectedGeometryJSONSHA256':spec['extractedGeometryJSONSHA256'],'arrays':{}}
 if result['geometryJSONSHA256']!=result['expectedGeometryJSONSHA256']:
  # Blender/JSON serialization drift is a separate reimplementation; don't claim exact.
  raise SystemExit(f'{asset}: private extracted geometry JSON differs from historical source; use Blender 4.3.2 and pinned environment.')
 for n,expected in spec['privateGeneratedArrays'].items():
  p=d/n;actual=array_digest(p);result['arrays'][n]={'SHA256':sha(p),'semanticArraySHA256':actual,'expectedSemanticSHA256':expected['semanticArraySHA256']}
  if actual!=expected['semanticArraySHA256']:raise SystemExit(f'{asset}: extracted source positions/index/component arrays differ: {n}')
 (d/'source-preparation-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
def make_freeze(d):
 files=[]
 for p in d.iterdir():
  if p.is_file():files.append(p)
 for sub in ['train','candidate','preflight','annotation']:
  if (d/sub).exists():files.extend(p for p in (d/sub).rglob('*')if p.is_file())
 files=[p for p in files if p.name!='candidate-freeze.json']
 assert not list((d/'evaluation').iterdir())
 (d/'candidate-freeze.json').write_text(json.dumps({'replayUTC':time.time(),'files':{str(p.relative_to(d)):sha(p)for p in sorted(set(files))},'historicalReceiptSeparate':True,'heldEmpty':True},indent=1))
def cluster_freeze(d):
 names=['assembled-before','final-joint']
 obj={'replay':True,'train':{str(p.relative_to(d)):sha(p)for p in sorted((d/'train').glob('*'))},'observations':{str(p.relative_to(d)):sha(p)for p in sorted((d/'preflight').glob('*'))if p.is_file()}}
 for n in names:obj[n]={'mesh':sha(d/f'candidate/{n}.npz'),'controls':sha(d/f'candidate/{n}-controls.json')}
 (d/'candidate/frozen.json').write_text(json.dumps(obj,indent=1))
def experiment(name,d,args,env):
 for dd in ['train','candidate','evaluation','preflight','annotation']:(d/dd).mkdir(exist_ok=False)
 # acquire.py expects train/H and train/M absent, which holds.
 if name in EARLY:
  helper=d.parents[1]/'early_runner.py'
  spec=importlib.util.spec_from_file_location('original_early_runner',helper)
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  result=module.actual_run(name,d,env,args.blender)
  gate=json.loads(result.read_text())['primaryGate'if name=='rich-section'else 'gate']
  return {'privateResultPath':str(result),'replayResultSHA256':sha(result),'gate':gate}
 if name=='cluster':
  for script in ['capture_train.py','track_observations.py','track_lower_dense.py','fit_cluster.py']:run([sys.executable,d/script],d,env)
  cluster_freeze(d)
 elif name=='correspondence':
  run([sys.executable,d/'capture.py'],d,env)
  shutil.copyfile(args.manual_marks,d/'annotation/marks.json')
  run([sys.executable,d/'correspondence.py'],d,env);make_freeze(d)
 elif name in ['oracle-ids','visible-ridges']:
  run([sys.executable,d/'capture.py'],d,env);run([sys.executable,d/'fit.py'],d,env);make_freeze(d)
 elif name=='visible-selection':
  run([sys.executable,d/'initial_capture.py'],d,env)
  shutil.copyfile(args.visible_marks,d/'annotation/marks.json')
  run([sys.executable,d/'marker_capture.py'],d,env);run([sys.executable,d/'solve.py'],d,env);make_freeze(d)
 elif name=='targeted-side':
  run([sys.executable,d/'policy.py'],d,env)
  for arm in ['G','T']:
   for idx in [0,1]:run([sys.executable,d/'capture_extra.py',arm,str(idx)],d,env)
  run([sys.executable,d/'fit_extra.py'],d,env)
  run([sys.executable,d/'freeze.py'],d,env)
 elif name=='two-pendant':
  for script in ['capture_existing_masks.py','assess_support.py','observe.py']:run([sys.executable,d/script],d,env)
  run([sys.executable,d/'fit.py','A'],d,env)
  run([sys.executable,d/'fit.py','B'],d,env)
  run([sys.executable,d/'freeze.py'],d,env)
 elif name=='adaptive':
  run([sys.executable,d/'acquire.py','M'],d,env);run([sys.executable,d/'acquire.py','H'],d,env);make_freeze(d)
 run([sys.executable,d/'evaluate.py'],d,env)
 result=d/'evaluation'/('result.json'if name=='cluster'else 'receipt.json')
 return {'privateResultPath':str(result),'replayResultSHA256':sha(result),'gate':json.loads(result.read_text())['gate']}
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('--study',choices=list(STUDIES)+['all-keqing','all'],default='all')
 a.add_argument('--keqing-fbx',type=Path);a.add_argument('--ayaka-fbx',type=Path);a.add_argument('--manual-marks',type=Path,help='External private 172 marks JSON, original exact hash required for reproduction.')
 a.add_argument('--visible-marks',type=Path,help='Exact external private 16 visible selection marks JSON.')
 a.add_argument('--workdir',type=Path,help='Fresh outside-repository private output directory (must not exist).')
 a.add_argument('--blender',default='blender');a.add_argument('--qa-dir',type=Path,help='Path to canonical Animaker base/qa; auto-detected from repository parents.')
 a.add_argument('--prepare-only',action='store_true',help='Verify/extract actual external source only, not a replay.')
 a.add_argument('--stored-results',action='store_true',help='Display actual stored aggregate, not a replay; no external source required.')
 args=a.parse_args()
 aggregate=json.loads((RECEIPTS/'aggregate-results.json').read_text())
 if args.stored_results:
  print(json.dumps(aggregate,indent=2));return
 if not args.workdir:raise SystemExit('--workdir is required; use fresh path outside repo')
 work=args.workdir.resolve()
 repo=next((p for p in HERE.parents if (p/'base/qa/strict_crossing_gate.py').is_file()),None)
 if work.exists() or (repo is not None and (work==repo or repo in work.parents)) or HERE in work.parents:raise SystemExit('Use a NEW PRIVATE directory OUTSIDE the repository.')
 selected=list(STUDIES)if args.study=='all'else ([k for k,v in STUDIES.items()if v[0]=='keqing']if args.study=='all-keqing'else (['visible-selection','targeted-side','two-pendant']if args.study=='two-pendant'else (['visible-selection','targeted-side']if args.study=='targeted-side'else [args.study])))
 ids=json.loads((RECEIPTS/'source-identities.json').read_text())
 for asset in {STUDIES[n][0]for n in selected}:
  src=getattr(args,asset+'_fbx')
  if src is not None:setattr(args,asset+'_fbx',src.resolve())
  verify_input(getattr(args,asset+'_fbx'),ids[asset])
 if 'correspondence'in selected and not args.prepare_only:
  if not args.manual_marks or not args.manual_marks.is_file():raise SystemExit('Exact correspondence replay also requires external private manual mark input; stored results remain accessible without them.')
  args.manual_marks=args.manual_marks.resolve()
  if sha(args.manual_marks)!=aggregate['correspondence']['annotation']['externalManualMarkInputSHA256']:raise SystemExit('Manual marks SHA differs from historical 172-point input. Do not label a new annotation as exact replay.')
 if 'visible-selection'in selected and not args.prepare_only:
  if not args.visible_marks or not args.visible_marks.is_file():raise SystemExit('Exact visible-selection replay requires external private visible marks; stored results remain accessible.')
  args.visible_marks=args.visible_marks.resolve()
  if sha(args.visible_marks)!='edf77fa0ddc2bd98a52e91afe57febe9de8944b28e32309009021c26a5948234':raise SystemExit('Visible marks SHA differs from historical 16-mark input.')
 env=os.environ.copy()
 if ('cluster'in selected or 'two-pendant'in selected or EARLY.intersection(selected)) and not args.prepare_only:
  qa=(args.qa_dir.resolve()if args.qa_dir else (repo/'base/qa'if repo else None))
  if not qa or not (qa/'strict_crossing_gate.py').is_file():raise SystemExit('Selected geometry studies need canonical --qa-dir <Animaker>/base/qa.')
  env['ANIMAKER_QA_DIR']=str(qa)
 work.mkdir(mode=0o700);code=work/'code';shutil.copytree(HERE/'code',code)
 for asset in sorted({STUDIES[n][0]for n in selected}):source_prepare(asset,getattr(args,asset+'_fbx'),code,args.blender,ids[asset],env)
 if args.prepare_only:print('Private actual source extraction verified; no experiment replay.');return
 results={}
 for name in selected:
  asset,sub=STUDIES[name];results[name]=experiment(name,code/asset/sub,args,env);results[name]['historicalResultSHA256']=aggregate[name]['resultSHA256']
 (work/'replay-receipt.json').write_text(json.dumps(results,indent=2)+'\n');print('Replay complete; timing/manifest metadata may differ. Private outputs:',work,flush=True)
if __name__=='__main__':main()
