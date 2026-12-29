"""Prospective exact root-released paired source-only finite search, no B/mixture."""
from pathlib import Path
import json,hashlib,os,sys,time,subprocess
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
assert len(sys.argv)==2 and H(D/'FINAL-PREFIT.sha256')==sys.argv[1]
for l in (D/'FINAL-PREFIT.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert H(D/p)==h
assert not any((D/p).exists()for p in ('candidate-progress.jsonl','candidates.json','candidate-output-freeze.json','actual-result.json','comparison-run.json','comparison-fit.log','comparison-evaluation.log'))
q=J(D/'source-qualification.json');sr=J(D/'source-qualification-run.json');ad=J(D/'blind-admission.json')
assert q['qualified']and all(q['gates'].values()) and sr['status']=='actual fixed28 source-only qualified'and sr['returncode']==0 and sr['stop_reason']is None and sr['wall_s']<=60 and sr['max_sampled_RSS_KiB']<=2621440
assert sr['source_prefit_sha256']==H(D/'SOURCE-PREFIT.sha256')and q['private_truth_sha256']==H(D/'private-source-truth.json')and q['blind_observations_sha256']==H(D/'blind-observations.json')==ad['blind_observations_sha256']and ad['source_qualification_sha256']==H(D/'source-qualification.json')
first=J(D/'first-import-failure/source-qualification-run.json')
assert first['returncode']==1 and first['source_prefit_sha256']==H(D/'SOURCE-PREFIT-first-import-attempt.sha256') and first['status']=='source-only acquisition implementation/resource STOP'
source_spent=first['wall_s']+sr['wall_s'];assert source_spent<=60 and first['max_sampled_RSS_KiB']<=2621440
for l in (D/'SOURCE-PREFIT.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert H(D/p)==h
def own_rss(pid):
 todo=[pid];seen=set();sum_=0
 while todo:
  p=todo.pop()
  if p in seen:continue
  seen.add(p);b=Path('/proc')/str(p)
  try:
   for l in (b/'status').read_text().splitlines():
    if l.startswith('VmRSS:'):sum_+=int(l.split()[1]);break
   for t in (b/'task').iterdir():
    try:todo.extend(int(v)for v in (t/'children').read_text().split())
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 return sum_
start=time.monotonic();cap=360.;limit=2621440;stages=[];status='incomplete'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def stage(name,cmd):
 remaining=cap-source_spent-(time.monotonic()-start)-15
 if remaining<=0:return False
 t=time.monotonic();peak=0;reason=None
 with (D/(name+'.log')).open('x')as log:
  p=subprocess.Popen(['nice','-n','5',sys.executable,*cmd],cwd=D,env=env,stdout=log,stderr=log)
  while p.poll()is None:
   peak=max(peak,own_rss(p.pid))
   if peak>limit or time.monotonic()-t>remaining:
    reason='RSS cap'if peak>limit else 'combined active wall cap';p.terminate()
    try:p.wait(timeout=12)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    break
   time.sleep(.12)
  rc=p.wait()
 row={'stage':name,'cmd':cmd,'returncode':rc,'stop_reason':reason,'wall_s':time.monotonic()-t,'sampled_own_tree_peak_RSS_KiB':peak,'log_sha256':H(D/(name+'.log'))}
 stages.append(row);print(row,flush=True);return rc==0 and reason is None
try:
 if not stage('comparison-fit',['fit_comparison.py',sys.argv[1]]):status='actual blind finite-search implementation/resource STOP';raise SystemExit(0)
 assert H(D/'blind-observations.json')==q['blind_observations_sha256']and len(J(D/'candidates.json')['rows'])==28
 write(D/'candidate-output-freeze.json',{'scope':'Freeze both blind actual source-only pure expression search predictions before independent true author evaluator.','candidate_sha256':H(D/'candidates.json'),'blind_sha256':H(D/'blind-observations.json'),'source_qualification_sha256':H(D/'source-qualification.json')})
 if not stage('comparison-evaluation',['evaluate_comparison.py']):status='actual source comparison evaluator failure';raise SystemExit(0)
 a=J(D/'actual-result.json');status='scoped M advantage'if a['scoped_M_advantage']else 'strict source-mechanism comparison reject'
finally:
 out={'scope':'Single separately released Q8/e2 source-only comparison, same native pure trajectories, not learned B or mixed/held geometry.','final_prefit_sha256':H(D/'FINAL-PREFIT.sha256'),'source_qualification_run_sha256':H(D/'source-qualification-run.json'),'source_qualification_wall_s':sr['wall_s'],'first_import_failure_wall_s':first['wall_s'],'combined_source_active_wall_s':source_spent,'stages':stages,'status':status,'candidate_phase_wall_s':time.monotonic()-start,'combined_measured_active_wall_s':source_spent+time.monotonic()-start,'peak_sampled_RSS_KiB':max([first['max_sampled_RSS_KiB'],sr['max_sampled_RSS_KiB']]+[x['sampled_own_tree_peak_RSS_KiB']for x in stages]),'cap_active_wall_s':cap,'cap_RSS_KiB':limit}
 write(D/'comparison-run.json',out)
