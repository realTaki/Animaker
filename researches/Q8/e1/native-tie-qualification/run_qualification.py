"""One explicitly released source-only tie witness diagnostic; no compile, fitter or browser."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert len(sys.argv)==2 and H(D/'PREFREEZE.sha256')==sys.argv[1]
for l in (D/'PREFREEZE.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert H(D/p)==h
for p in ('qualification-run.json','qualification-result.json','selected-anchors.json','native-tie-witnesses.jsonl','source-tie.log'):assert not(D/p).exists()
def rss(pid):
 b=Path('/proc')/str(pid)
 try:
  for l in (b/'status').read_text().splitlines():
   if l.startswith('VmRSS:'):return int(l.split()[1])
 except(FileNotFoundError,ProcessLookupError):pass
 return 0
t=time.monotonic();limit=2621440;cap=90.;peak=0;reason=None
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with (D/'source-tie.log').open('x')as log:
 p=subprocess.Popen(['nice','-n','5',sys.executable,'qualify_native_tie.py'],cwd=D,env=env,stdout=log,stderr=log)
 while p.poll()is None:
  peak=max(peak,rss(p.pid))
  if peak>limit or time.monotonic()-t>=cap-5:
   reason='RSS cap'if peak>limit else 'wall cap';p.terminate()
   try:p.wait(timeout=4)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   break
  time.sleep(.12)
status='source exact tie diagnostic implementation/resource STOP'
if p.returncode==0 and reason is None:
 r=json.loads((D/'qualification-result.json').read_text());status='source-only actual native tie diagnostic qualified'if r['qualified']else 'source-only actual tie diagnostic gate STOP'
out={'scope':'Single source-native registered-pixel diagnostic, no A/B or held.','prefreeze_sha256':H(D/'PREFREEZE.sha256'),'status':status,'wall_s':time.monotonic()-t,'max_sampled_RSS_KiB':peak,'cap_wall_s':cap,'cap_RSS_KiB':limit,'one_CPU_thread':True,'returncode':p.returncode,'stop_reason':reason,'log_sha256':H(D/'source-tie.log')}
with (D/'qualification-run.json').open('x')as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(out,indent=2),flush=True)
