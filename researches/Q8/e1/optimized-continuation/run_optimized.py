"""Single optimized Q8/e1 CPU continuation; explicit root release of exact OPTIMIZED-PREFIT."""
from pathlib import Path
import json,hashlib,os,subprocess,time,sys
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def own_tree_rss(pid):
 done=set();todo=[pid];rss=0
 while todo:
  p=todo.pop()
  if p in done:continue
  done.add(p);base=Path('/proc')/str(p)
  try:
   for l in (base/'status').read_text().splitlines():
    if l.startswith('VmRSS:'):rss+=int(l.split()[1]);break
   for t in (base/'task').iterdir():
    try:todo.extend(int(x)for x in (t/'children').read_text().split())
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 return rss
assert len(sys.argv)==2 and sys.argv[1]==H(D/'OPTIMIZED-PREFIT.sha256')
for l in (D/'OPTIMIZED-PREFIT.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert H(D/p)==h
for p in ('run-final-receipt.json','pure-A-calibration.json','pure-A-calibration-progress.jsonl','B-ridge-model.npy','calibration-freeze.json','held-candidates.json','candidate-output-freeze.json','evaluation-private','actual-native-result.json','actual-stock-receipt.json','PHX-stock-run-receipt.json'):assert not(D/p).exists()
start=time.monotonic();stages=[];status='incomplete';total_cap=720;rss_limit=2621440
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def stage(name,script,cap):
 remaining=total_cap-(time.monotonic()-start)-15
 if remaining<=0:return False
 cap=min(float(cap),remaining);t=time.monotonic();peak=0;reason=None
 with (D/(name+'.log')).open('x')as log:
  p=subprocess.Popen(['nice','-n','5',sys.executable,script],cwd=D,env=env,stdout=log,stderr=log)
  while p.poll()is None:
   peak=max(peak,own_tree_rss(p.pid))
   if peak>rss_limit or time.monotonic()-t>cap:
    reason='own process-tree RSS cap'if peak>rss_limit else 'stage/overall wall cap';p.terminate()
    try:p.wait(timeout=12)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    break
   time.sleep(.12)
  re=p.wait()
 stages.append(dict(stage=name,script=script,wall_s=time.monotonic()-t,conservative_peak_sum_RSS_KiB=peak,returncode=re,stop_reason=reason,log_sha256=H(D/(name+'.log'))))
 print(stages[-1],flush=True)
 return re==0 and reason is None
try:
 if not stage('final-cache-readback','check_locked_inputs.py',45):status='source/cache identity STOP';raise SystemExit(0)
 if not stage('final-source-physical-readback','check_source_physical.py',35)or not J(D/'source-physical-preflight.json')['qualified']:status='source-only physical feasibility STOP';raise SystemExit(0)
 if not stage('final-pure-calibration','calibrate_progress.py',200):status='pure calibration implementation/resource failure';raise SystemExit(0)
 if not J(D/'pure-A-calibration.json')['gate']:status='pure A development qualification STOP; no B or held';raise SystemExit(0)
 if not stage('final-held-acquisition','acquire_held.py',60):status='held source acquisition error';raise SystemExit(0)
 if not J(D/'held-source-qualification.json')['qualified']:status='held source support STOP; no matched held candidate';raise SystemExit(0)
 if not stage('final-held-inversion','predict_held.py',200):status='held candidate inversion incomplete';raise SystemExit(0)
 write(D/'candidate-output-freeze.json',{'scope':'Actual two blind held candidate rows frozen before independent source evaluation.','candidate_sha256':H(D/'held-candidates.json'),'held_measurement_sha256':H(D/'held-measurements.json'),'calibration_freeze_sha256':H(D/'calibration-freeze.json')})
 if not stage('final-held-native','evaluate_native.py',360):status='actual held native evaluation incomplete';raise SystemExit(0)
 status='complete frozen optimized Dot CPU held result; pending separate authorized PHX native stock'
finally:
 write(D/'run-final-receipt.json',{'scope':'Single released exact-forward optimized continuation, original STOP preserved. No after-held tuning. Conservative sum RSS includes own descendants.','prefit_sha256':H(D/'OPTIMIZED-PREFIT.sha256'),'stages':stages,'result_status':status,'overall_wall_s':time.monotonic()-start,'max_own_tree_sum_RSS_KiB':max([r['conservative_peak_sum_RSS_KiB']for r in stages],default=0),'cap_wall_s':total_cap,'cap_RSS_KiB':rss_limit})
