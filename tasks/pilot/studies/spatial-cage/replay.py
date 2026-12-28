#!/usr/bin/env python3
"""Run actual original spatial-cage and single anatomical refinement in prepared work."""
import argparse,json,hashlib,shutil,subprocess,sys,os
from pathlib import Path
import numpy as np
from PIL import Image
H=Path(__file__).resolve().parent
R=json.load(open(H/'results/receipt.json')); a=argparse.ArgumentParser(description=__doc__)
a.add_argument('--work',type=Path,required=True,help='Fresh workspace produced by prior carrier-structure/replay.py --prepare-only')
a.add_argument('--baseline-render',type=Path,required=True,help='Original exact baseline-actual prefix (PNG and JSON)')
a.add_argument('--prepare-only',action='store_true');a.add_argument('--no-render',action='store_true')
x=a.parse_args();W=x.work.resolve();D=W/'fresh-head';S=W/'study'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def req(p,v):
 if sha(p)!=v:raise RuntimeError(f'SHA differs for {p}')
req(S/'baseline.glb',R['baselineGlbSHA']);req(S/'cameras.json',R['cameraConfigSHA'])
req(W/'tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4',R['sourceVideoSHA'])
if D.exists() and any(D.iterdir()):raise RuntimeError('Fresh head subdirectory must be empty')
D.mkdir(parents=True,exist_ok=True)
for p in (H/'src').iterdir():shutil.copy2(p,D/p.name)
shutil.copy2(H/'results/registration.json',S/'baseline-source-contour.json')
for ext,key in [('png','baselineActualPngSHA'),('json','baselineActualJsonSHA')]:
 p=Path(str(x.baseline_render)+'.'+ext);req(p,R[key]);shutil.copy2(p,S/('baseline-actual.'+ext)) if p.resolve()!=(S/('baseline-actual.'+ext)).resolve() else None
s0=json.load(open(S/'baseline-source-contour.json'));s=s0['scale'];dx,dy=s0['translation']
for i,c in enumerate(json.load(open(S/'cameras.json'))):
 dxx=dx-12*np.sin(np.deg2rad(c['yaw']));im=Image.open(S/f'source-frame-{c["bare"]:03}.png').convert('RGB')
 p=D/f'source-{i}.png';im.transform((480,520),Image.Transform.AFFINE,(1/s,0,-dxx/s,0,1/s,-dy/s),resample=Image.Resampling.BILINEAR,fillcolor=(192,194,196)).save(p)
 req(p,R['registeredSourceSHA'][p.name])
print('Actual external source, exact baseline and six fixed registered view PNGs verified.',flush=True)
if x.prepare_only:sys.exit(0)
def run(*args):
 env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
 subprocess.run(list(map(str,args)),cwd=W,env=env,check=True)
def py(p):run(sys.executable,D/p)
def verify(name):req(D/name,R['actualOutputSHA'][name])
py('fresh.py');verify('candidate.glb');verify('candidate.npz');py('anatomy.py')
for f in ['anatomy-baseline.glb','anatomy.glb','anatomy-candidate.npz']:verify(f)
print('All three actual original candidate GLB SHA values verified.',flush=True)
if x.no_render:sys.exit(0)
run('./node_modules/.bin/esbuild','pilot-view.ts','--bundle','--format=iife','--outfile=study/view-bundle.js')
for name,prefix in [('candidate.glb','candidate-actual'),('anatomy-baseline.glb','anatomy-baseline-actual'),('anatomy.glb','anatomy-actual')]:
 p=subprocess.run([sys.executable,'capture_pilot.py',str(D/name),str(D/prefix)],cwd=W)
 # A Chromium close race can return nonzero after the exact PNG/JSON has already
 # been captured. Validate both artifacts instead of accepting a missing render.
 verify(prefix+'.png');verify(prefix+'.json')
 if p.returncode:print('Capture returned',p.returncode,'after exact artifacts; check close log',flush=True)
py('board.py');py('anatomy-board.py')
print('Actual standard capture and board outputs complete in',D)
