#!/usr/bin/env python3
"""Actual Q9/e3 source-only replay, no new paid/source acquisition."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
D=Path(__file__).parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--pilot',type=Path,required=True)
p.add_argument('--willow',type=Path,required=True)
p.add_argument('--work',type=Path,required=True)
p.add_argument('--no-render',action='store_true',help='Reproduce original two-guide geometry and failure receipts; skip actual browser capture.')
p.add_argument('--frozen-poses',action='store_true',help='With --no-render, perform expensive physical recomputation using frozen actual Browser Mixer matrices and exact candidate GLBs.')
x=p.parse_args();R=x.repo.resolve();W=x.work.resolve();B=x.pilot.resolve();V=x.willow.resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def req(p,h):
 if sha(p)!=h:raise RuntimeError('Exact input mismatch: '+str(p))
req(B,'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede');req(V,'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751')
req(R/'tasks/pilot/inputs/views/body/full-body-four-view.png','553c973c53587c65b7f02be2e32bf5f8117c5d51cb418727facf6bddd38fa5d2');req(R/'tasks/willow/inputs/views/body/full-body-four-view.png','e7effcb7a7478ec68ab92e141b17ca1a076adb5b6c42720273884f3b52882a28')
prov=json.loads((D/'results/source-provenance.json').read_text())
for n,h in prov['sharedHelpers'].items():req(R/n,h)
if W.exists() and any(W.iterdir()):raise RuntimeError('Use fresh empty output path')
W.mkdir(parents=True,exist_ok=True);shutil.copytree(D/'src',W,dirs_exist_ok=True)
shutil.copy2(R/'researches/Q4/e4/src/glb_io.py',W/'glb_io.py');shutil.copy2(R/'researches/Q4/e4/src/capture.mjs',W/'capture-original.mjs')
for role,p0 in [('pilot',B),('willow',V)]:(W/f'{role}-A.glb').symlink_to(p0)
(W/'node_modules').symlink_to(R/'node_modules',target_is_directory=True);env=dict(os.environ,E3_REPO=str(R),E3_PILOT_GLB=str(B),E3_WILLOW_GLB=str(V),OPENBLAS_NUM_THREADS='1')
def run(*cmd):subprocess.run([str(t)for t in cmd],cwd=W,env=env,check=True)
def same(n):req(W/n,sha(D/'results'/n));print(n,'exact',sha(W/n),flush=True)
run(sys.executable,'source-observe.py');same('source-observations.json')
run(sys.executable,'prepare.py');req(W/'guides.json',json.loads((D/'results/guide-receipt.json').read_text())['actualGuideDataSHA'])
run('node','generate.mjs');run(sys.executable,'export.py');same('build-receipt.json')
run(sys.executable,'mechanism.py');same('mechanism-receipt.json')
run(sys.executable,'prospective.py');same('prospective-local-domain.json')
if x.no_render and x.frozen_poses:
 for role in ['pilot','willow']:
  n=f'{role}-actual.png.json';shutil.copy2(D/'results'/n,W/n);run(sys.executable,'posed-audit.py',role);same(f'{role}-posed-audit.json')
if not x.no_render:
 run('node_modules/.bin/esbuild','view.mjs','--bundle','--format=esm','--outfile=view.bundle.mjs')
 for role in ['pilot','willow']:run('bash','render.sh',role);run(sys.executable,'posed-audit.py',role)
 run(sys.executable,'boards.py')
 print('Actual fresh GPU captures vary at a few AA edge pixels; source registration remains frozen, compare recomputed visual and physical metrics rather than assert identical GPU bytes.')
