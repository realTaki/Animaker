#!/usr/bin/env python3
"""Actual Q4/e4 replay on explicit exact role baseline and source inputs.
No new source/generative calls, no dependency installation, no server exposure."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
D=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--neutral-source',type=Path,required=True)
p.add_argument('--work',type=Path,required=True)
p.add_argument('--no-render',action='store_true')
x=p.parse_args()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
repo=x.repo.resolve();B=x.baseline.resolve();N=x.neutral_source.resolve();W=x.work.resolve();sheet=repo/'researches/Q4/e4/inputs/expression-reference.png'
for p0,s in [(B,'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'),(N,'dd6f4bc696e4890f7166c2ddd8c0daefdd25c383398091339b46d225e99b2ad5'),(sheet,'8cf3f94ed0ebe2c4ae75e23da8f1a736b56ccf53793a3b536bfdc0041c620c6a')]:
 if sha(p0)!=s:raise RuntimeError('Exact actual source input differs: '+str(p0))
if W.exists() and any(W.iterdir()):raise RuntimeError('Use fresh empty output directory')
W.mkdir(parents=True,exist_ok=True)
shutil.copytree(D/'src',W,dirs_exist_ok=True)
(W/'node_modules').symlink_to(repo/'node_modules',target_is_directory=True)
env=dict(os.environ,E4_REPO=str(repo),E4_BASE_GLB=str(B),E4_NEUTRAL_PNG=str(N),E4_SHEET=str(sheet),OPENBLAS_NUM_THREADS='1')
def run(*cmd):subprocess.run([str(x) for x in cmd],cwd=W,env=env,check=True)
def same(out,truth): 
 a,b=sha(W/out),sha(D/'results'/truth);print(out,'exact',a==b,a,flush=True)
 if a!=b:raise RuntimeError('Frozen actual outcome differs: '+out)
run(sys.executable,'observe.py');same('observations.json','observations.json')
run(sys.executable,'build.py');same('fit-receipt.json','fit-receipt.json');same('linear-path-precheck.json','linear-path-precheck.json')
run(sys.executable,'repair/clearance.py');same('repair/clearance-solve.json','clearance-solve.json')
if not x.no_render:
 run('node_modules/.bin/esbuild','view.mjs','--bundle','--format=esm','--outfile=view.bundle.mjs')
 for a in ['generic','personal']:
  run('bash','render.sh',a);run('bash','render.sh',a,'heldid')
 run(sys.executable,'make_board.py');run(sys.executable,'aggregate.py')
 print('Fresh GPU raster may differ at edge pixels; actual browser hashes and metrics are recorded, not silently claimed byte-identical.')
