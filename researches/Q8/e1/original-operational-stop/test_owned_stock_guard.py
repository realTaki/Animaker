"""Process-only fail-path test. No browser, source model, candidate, or held data.
The direct child mimics a separate-session launcher and escaped descendant.
Verify real kernel pidfd signals, no unrelated sentinel signaling, and
pre-spawn-intent recovery when post-Popen anchor never committed."""
import json,os,signal,subprocess,sys,time,types
from pathlib import Path
from owned_stock_guard import D,proc,OwnedStockGuard,write_launch_intent,write_launch_anchor
child_code="""
import subprocess,sys,time,signal,json,os
from pathlib import Path
signal.signal(signal.SIGTERM,signal.SIG_IGN)
profile=Path(sys.argv[1].split('=',1)[1]);marker=profile.parent/'escaped.json'
code='import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(90)'
child=subprocess.Popen([sys.executable,'-c',code,'--profile-cache='+str(profile/'child-cache')],start_new_session=True)
marker.write_text(json.dumps({'pid':child.pid}))
time.sleep(90)
"""
def stage(root,mode):
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 root=Path(root);profile=root/'dist'/'animake-stock-qa'/'run-owned-fixture'/'profile';profile.mkdir(parents=True)
 # parent constructs guard before stage publishes launch
 time.sleep(.3)
 write_launch_intent(profile,root)
 p=subprocess.Popen([sys.executable,'-c',child_code,'--user-data-dir='+str(profile)],start_new_session=True)
 if mode=='anchor':
  write_launch_anchor(types.SimpleNamespace(proc=p,profile=profile,_session=p.pid,_group_at_launch=p.pid),root)
 deadline=time.monotonic()+3
 while not (profile.parent/'escaped.json').exists():
  assert time.monotonic()<deadline;time.sleep(.04)
 g=json.loads((profile.parent/'escaped.json').read_text())['pid']
 (root/'fixture-pids.json').write_text(json.dumps({'browser':p.pid,'escaped':g,'stage':os.getpid()}))
 if mode=='before_anchor_exit':
  os._exit(0)
 time.sleep(90)
if len(sys.argv)==3:
 stage(sys.argv[1],sys.argv[2]);sys.exit()
tag=sys.argv[1] if len(sys.argv)>1 else 'guard-self-test'
root=D/tag;root.mkdir(exist_ok=False)
out={}
sentinel=subprocess.Popen([sys.executable,'-c','import time;time.sleep(90)','--user-data-dir='+str(root/'unrelated-profile')],start_new_session=True)
try:
 for mode in ('anchor','before_anchor_exit'):
  r=root/mode;r.mkdir();p=subprocess.Popen([sys.executable,__file__,str(r),mode])
  guard=OwnedStockGuard(p.pid,r);deadline=time.monotonic()+5
  while not (r/'fixture-pids.json').is_file():
   guard.snap();assert time.monotonic()<deadline;time.sleep(.05)
  ids=json.loads((r/'fixture-pids.json').read_text())
  if mode=='anchor':
   assert guard.snap() and guard.anchor is not None
   p.terminate() # fixture ignores to exercise hard guard
  else:
   p.wait(timeout=2)
   assert not (r/'stock-launch-anchor.json').exists()
  receipt=guard.reap(time.monotonic()+7,p)
  assert receipt['browser_cleanup_verified'] and not receipt['remaining_verified_browser_pids']
  signalled={x['pid']for x in receipt['signals_sent']}
  assert ids['browser']in signalled and ids['escaped']in signalled and sentinel.pid not in signalled
  assert sentinel.poll()is None
  assert all((proc(ids[k])is None or proc(ids[k])['state']=='Z') for k in ('browser','escaped'))
  out[mode]={'fixture_raw_ids':ids,'guard_receipt':receipt,'unrelated_sentinel_preserved':True}
finally:
 sentinel.terminate();sentinel.wait(timeout=3)
with (D/(tag+'-receipt.json')).open('x')as f:json.dump({'scope':'Real local kernel process-lifecycle fixture only; no source model, candidate or held acquisition.', 'cases':out,'all_passed':True},f,indent=2);f.write('\n')
print('2/2 exact run-owned guard cases, unrelated sentinel unaffected')
