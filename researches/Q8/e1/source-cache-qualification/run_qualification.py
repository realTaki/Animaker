"""One explicitly root-released actual source-only exact cache qualification. No fitter."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert len(sys.argv)==2 and H(D/'PREFREEZE.sha256')==sys.argv[1]
for l in (D/'PREFREEZE.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert H(D/p)==h
for p in ('qualification-run.json','qualification-result.json','pure-forward-rows.jsonl','indexed_owner_raster.so','compile.log','source-pure-forward.log'):assert not(D/p).exists()
def rss(pid):
 todo=[pid];seen=set();s=0
 while todo:
  p=todo.pop()
  if p in seen:continue
  seen.add(p);b=Path('/proc')/str(p)
  try:
   for l in (b/'status').read_text().splitlines():
    if l.startswith('VmRSS:'):s+=int(l.split()[1]);break
   for k in (b/'task').iterdir():
    try:todo.extend(int(x)for x in (k/'children').read_text().split())
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 return s
start=time.monotonic();cap=180.;limit=2621440;stages=[];env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
status='incomplete'
def stage(name,cmd):
 t=time.monotonic();peak=0;reason=None
 if t-start>=cap-5:return False
 with (D/(name+'.log')).open('x')as log:
  p=subprocess.Popen(['nice','-n','5',*cmd],cwd=D,env=env,stdout=log,stderr=log)
  while p.poll() is None:
   peak=max(peak,rss(p.pid))
   if peak>limit or time.monotonic()-start>=cap-5:
    reason='RSS cap'if peak>limit else 'overall wall cap';p.terminate()
    try:p.wait(timeout=4)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    break
   time.sleep(.12)
 row={'stage':name,'command':cmd,'wall_s':time.monotonic()-t,'max_sampled_own_tree_RSS_KiB':peak,'returncode':p.returncode,'stop_reason':reason,'log_sha256':H(D/(name+'.log'))}
 stages.append(row);print(row,flush=True);return p.returncode==0 and reason is None
try:
 if not stage('compile',['g++','-O3','-std=c++17','-fPIC','-shared','indexed_owner_raster.cpp','-o','indexed_owner_raster.so']):status='compiler/resource STOP';raise SystemExit(0)
 if not stage('source-pure-forward',[sys.executable,'qualify_static_forward.py']):status='source exact parity/resource STOP';raise SystemExit(0)
 r=json.loads((D/'qualification-result.json').read_text());status='source-only exact cache qualification'if r['qualified']else 'source-only exact cache qualification gate STOP'
finally:
 out={'scope':'Source-only same-input actual forward parity and timing, no A/B fitting or held.','prefreeze_sha256':H(D/'PREFREEZE.sha256'),'status':status,'wall_s':time.monotonic()-start,'max_sampled_RSS_KiB':max([r['max_sampled_own_tree_RSS_KiB']for r in stages],default=0),'cap_wall_s':cap,'cap_RSS_KiB':limit,'one_CPU_thread':True,'stages':stages}
 with (D/'qualification-run.json').open('x')as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
