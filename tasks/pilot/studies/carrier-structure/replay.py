#!/usr/bin/env python3
"""Source-only reproduction of three Pilot role studies in a fresh work directory."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import cv2
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent
R=json.loads((HERE/'result.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(path,digest):
 if sha(path)!=digest:raise RuntimeError(f'Input mismatch: {path}')
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--repo',required=True,type=Path,help='Existing Animake git checkout with node_modules')
 ap.add_argument('--baseline',required=True,type=Path,help='Exact original ordinary production Pilot GLB')
 ap.add_argument('--work',required=True,type=Path,help='New empty disposable study directory')
 ap.add_argument('--prepare-only',action='store_true',help='Verify and stage source, without renders or fitting')
 ap.add_argument('--baseline-render',type=Path,help='Optional original render prefix ending baseline-actual; provide matching PNG and JSON')
 x=ap.parse_args();repo=x.repo.resolve(); baseline=x.baseline.resolve();work=x.work.resolve()
 require(baseline,R['baselineGlbSHA'])
 if work.exists() and any(work.iterdir()):raise RuntimeError('Study directory must be empty')
 work.mkdir(parents=True,exist_ok=True)
 # Restore the actual original source rather than accidentally fitting a newer role.
 with subprocess.Popen(['git','-C',str(repo),'archive','--format=tar',R['sourceCommit'],'tasks/pilot','base','package.json'],stdout=subprocess.PIPE)as src:
  subprocess.run(['tar','-xf','-','-C',str(work)],stdin=src.stdout,check=True)
  src.stdout.close()
  if src.wait()!=0:raise RuntimeError('Pinned original source unavailable')
 if not (repo/'node_modules/.bin/esbuild').exists():raise RuntimeError('Provide the existing project node_modules')
 (work/'node_modules').symlink_to(repo/'node_modules',target_is_directory=True)
 for p in (HERE/'src').iterdir():shutil.copy2(p,work/p.name)
 s=work/'study';s.mkdir()
 for name in ['cameras.json','fair-protocol.md','jaw-protocol.md','high-carrier-protocol.md']:
  shutil.copy2(HERE/'protocol'/name,s/name)
 require(s/'cameras.json', R['cameraConfigSHA'])
 shutil.copy2(baseline,s/'baseline.glb')
 video=work/R['sourceVideoRel'];require(video,R['sourceVideoSHA'])
 cap=cv2.VideoCapture(str(video))
 for f in R['sourceFrames']:
  cap.set(cv2.CAP_PROP_POS_FRAMES,f['frame']);ok,b=cap.read()
  if not ok:raise RuntimeError(f'Frame read failed: {f["frame"]}')
  rgb=cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
  if hashlib.sha256(rgb.tobytes()).hexdigest()!=f['rgbSHA']:raise RuntimeError(f'Source pixels changed: {f["frame"]}')
  Image.fromarray(rgb).save(s/f'source-frame-{f["frame"]:03}.png')
 cap.release()
 print(f'Staged pinned source, actual model and {len(R["sourceFrames"])} exact decoded images',flush=True)
 if x.prepare_only:return
 def run(*argv):
  print('RUN',*map(str,argv),flush=True);subprocess.run(list(map(str,argv)),cwd=work,check=True)
 def py(script,*args):run(sys.executable,script,*args)
 def ts(script):run('./node_modules/.bin/esbuild',script,'--bundle','--platform=node','--format=cjs','--outfile=study/run.cjs');run('node','study/run.cjs')
 run('./node_modules/.bin/esbuild','pilot-view.ts','--bundle','--format=iife','--outfile=study/view-bundle.js')
 if x.baseline_render:
  for ext,key in [('png','baselineActualPngSHA'),('json','baselineActualJsonSHA')]:
   src=Path(str(x.baseline_render)+'.'+ext);require(src,R[key]);shutil.copy2(src,s/('baseline-actual.'+ext))
 else:py('capture_pilot.py','study/baseline.glb','study/baseline-actual')
 py('paired-board.py')
 ts('study-rest-cage.ts')
 py('prepare-fair.py');py('solve-fair.py');ts('evaluate-fair.ts');py('export-fair.py')
 # Candidate identity checked before any comparison. A renderer/solver difference is shown rather than silently promoted.
 def candidate(i,file):
  actual=sha(s/file);expect=R['cases'][i]['candidateSHA']
  print('CANDIDATE',file,'actual',actual,'recorded',expect,'exact',actual==expect,flush=True)
  if actual!=expect:raise RuntimeError('Candidate bytes differ; examine environment/input before interpreting replay')
 candidate(0,'fair-candidate.glb')
 py('capture_pilot.py','study/fair-candidate.glb','study/fair-candidate-actual')
 py('paired-board.py','study/fair-candidate-actual.png','fair-candidate');py('audit-fair.py')
 py('prep-jaw.py');py('solve-jaw.py','--preflight');py('solve-jaw.py');ts('evaluate-jaw.ts');py('export-jaw.py')
 candidate(1,'jaw-candidate.glb')
 py('capture_pilot.py','study/jaw-candidate.glb','study/jaw-candidate-actual');py('jaw-board.py','study/jaw-candidate-actual.png','jaw-candidate');py('jaw-actual-observations.py');py('audit-jaw.py')
 py('carrier-observe.py');py('carrier-chart.py');py('pigment-anchors.py');py('prepare-carrier.py');py('prepare-high-carrier.py');py('solve-high-carrier.py');ts('evaluate-high-carrier.ts');py('export-high-carrier.py')
 candidate(2,'high-carrier.glb')
 py('capture_pilot.py','study/high-carrier.glb','study/high-carrier-actual');py('jaw-board.py','study/high-carrier-actual.png','high-carrier');py('audit-high-carrier.py');py('wire-high-carrier.py')
 print('All three exact candidate GLB hashes recovered. Outputs:',s,flush=True)
if __name__=='__main__':main()
