"""One source-only qualifier, no candidate. 60s source cap of 360s total."""
from pathlib import Path
import json,hashlib,sys,subprocess,time,os
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert len(sys.argv)==2 and H(D/'SOURCE-PREFIT.sha256')==sys.argv[1]
for l in (D/'SOURCE-PREFIT.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert H(D/p)==h
assert not any((D/p).exists()for p in ('source-qualification.json','source-observation-rows.jsonl','source-qualification-run.json','SOURCE-ROSTER.json','private-source-truth.json','blind-observations.json','blind-admission.json','candidates.json','candidate-output-freeze.json','actual-result.json','FINAL-PREFIT.sha256'))
def rss(pid):
 try:
  for l in (Path('/proc')/str(pid)/'status').read_text().splitlines():
   if l.startswith('VmRSS:'):return int(l.split()[1])
 except(FileNotFoundError,ProcessLookupError):pass
 return 0
t=time.monotonic();limit=2621440;cap=60.;peak=0;reason=None
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with (D/'source-qualification.log').open('x')as log:
 p=subprocess.Popen(['nice','-n','5',sys.executable,'qualify_source.py'],cwd=D,env=env,stdout=log,stderr=log)
 while p.poll()is None:
  peak=max(peak,rss(p.pid))
  if peak>limit or time.monotonic()-t>=cap-5:
   reason='RSS cap'if peak>limit else 'wall cap';p.terminate()
   try:p.wait(timeout=4)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   break
  time.sleep(.12)
status='source-only acquisition implementation/resource STOP'
if p.returncode==0 and reason is None:
 r=json.loads((D/'source-qualification.json').read_text());status='actual fixed28 source-only qualified'if r['qualified']else 'actual fixed28 source-only qualification STOP'
out={'scope':'Actual source-only fixed28 pure native author subframes, no candidate.','source_prefit_sha256':sys.argv[1],'status':status,'wall_s':time.monotonic()-t,'max_sampled_RSS_KiB':peak,'cap_wall_s':cap,'cap_RSS_KiB':limit,'one_CPU_thread':True,'returncode':p.returncode,'stop_reason':reason,'log_sha256':H(D/'source-qualification.log')}
with (D/'source-qualification-run.json').open('x')as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(out,indent=2),flush=True)
