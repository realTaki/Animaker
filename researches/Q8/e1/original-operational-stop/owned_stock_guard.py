"""Bounded fail-safe for this one stock stage's separate-session browser.
Identify via durable pre-spawn exact fresh profile intent, exact stage PID/start,
post-spawn PID/start/SID/PGID and same-UID verified ancestry. Signal only through
pidfds after identity recheck; no executable-name, broad PID/group, or port kill.
Original scientific protocol unchanged. On uncertainty preserve receipt/scratch.
"""
import json,os,signal,time
from pathlib import Path
D=Path(__file__).resolve().parent
def atom(path,x):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');os.replace(tmp,path)
def proc(pid):
 """Read only process identity metadata. PID start ticks guard reuse."""
 try:
  base=Path('/proc')/str(pid)
  if base.stat().st_uid!=os.getuid():return None
  s=(base/'stat').read_text().rsplit(')',1)[1].split()
  return {'pid':int(pid),'state':s[0],'ppid':int(s[1]),'pgid':int(s[2]),'sid':int(s[3]),'start':int(s[19])}
 except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,IndexError):return None
def child_rows(pid):
 out={};todo=[pid]
 while todo:
  x=todo.pop()
  if x in out:continue
  r=proc(x)
  if not r:continue
  out[x]=r
  try:
   for task in (Path('/proc')/str(x)/'task').iterdir():
    try:todo.extend(int(y)for y in (task/'children').read_text().split())
    except (OSError,ValueError):pass
  except OSError:pass
 return out
def profile_ok(profile,root):
 p=Path(profile);q=root/'dist'/'animake-stock-qa'
 return p.is_absolute() and p.name=='profile' and p.parent.name.startswith('run-') and p.parent.parent==q and p.resolve()==p and not (Path.home()/'snap/chromium/common').is_dir()
def profile_args(pid,profile,*,anchor_only=False):
 """Exact fresh command-line flag (or other exact profile-root argument); no process name guessing."""
 try:a=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\x00')
 except OSError:return False
 t=os.fsencode(str(profile))
 if anchor_only:return any(x==b'--user-data-dir='+t for x in a)
 return any(x==b'--user-data-dir='+t or x==t or x.startswith(t+b'/') or (b'='+t+b'/') in x for x in a)
def write_launch_intent(profile,root=D):
 r=proc(os.getpid());assert r and profile_ok(profile,root)
 path=root/'stock-launch-intent.json';assert not path.exists()
 atom(path,{'stage':r,'profile':str(profile),'scope':'Fresh run-owned profile committed before any separate-session child is launched.'})
def write_launch_anchor(browser,root=D):
 i=json.loads((root/'stock-launch-intent.json').read_text());q=proc(os.getpid());r=proc(browser.proc.pid)
 assert q and r and q['start']==i['stage']['start']and q['pid']==i['stage']['pid']
 assert r['ppid']==q['pid'] and r['sid']==r['pgid']==r['pid']==browser._session==browser._group_at_launch
 assert str(browser.profile)==i['profile'] and profile_ok(browser.profile,root)
 # exact Popen child identity even when argv wrapper is still execing.
 path=root/'stock-launch-anchor.json';assert not path.exists()
 atom(path,{'stage':q,'browser':r,'profile':str(browser.profile),'scope':'Exact own Popen child identity before browser CDP/context creation.'})
class OwnedStockGuard:
 def __init__(self,stage_pid,root=D):
  self.root=Path(root);self.stage=proc(stage_pid);assert self.stage
  self.known={};self.intent=None;self.anchor=None;self.events=[];self.uncertain=[]
 def _load(self):
  i=self.root/'stock-launch-intent.json';a=self.root/'stock-launch-anchor.json'
  if i.exists()and self.intent is None:
   v=json.loads(i.read_text());s=v['stage']
   if s['pid']!=self.stage['pid']or s['start']!=self.stage['start']or not profile_ok(v['profile'],self.root):
    self.uncertain.append('launch intent ownership mismatch');return
   self.intent=v
  if a.exists()and self.anchor is None and self.intent:
   v=json.loads(a.read_text());s=v['stage'];b=v['browser']
   if (s['pid']!=self.stage['pid']or s['start']!=self.stage['start']or v['profile']!=self.intent['profile']or
       b['ppid']!=s['pid']or b['start']<s['start']or not b['pid']==b['sid']==b['pgid']):
    self.uncertain.append('launch anchor identity mismatch');return
   self.anchor=b;self.known[b['pid']]=b
 def snap(self):
  self._load()
  current={}
  if not self.intent:return current
  profile=self.intent['profile']
  # A durable pre-spawn intent also covers parent death between Popen and
  # the post-spawn anchor journal: exact unique profile args + PID start.
  rows={}
  for p in Path('/proc').iterdir():
   if p.name.isdigit():
    r=proc(int(p.name))
    if r and r['start']>=self.stage['start'] and r['pid']!=self.stage['pid']:rows[r['pid']]=r
  alive_known={pid:r for pid,r in rows.items()if self.known.get(pid,{}).get('start')==r['start']}
  # Exact direct/new-session launch flag, including after stage death before
  # post-Popen journal. Do not seed arbitrary non-session-leader profile
  # arguments or unrelated same-UID process groups.
  launch_matches={pid:r for pid,r in rows.items()
                  if r['sid']==r['pgid'] and r['sid']!=self.stage['sid'] and r['pgid']!=self.stage['pgid']
                  and profile_args(pid,profile,anchor_only=True)}
  # A journaled or exactly observed session anchor is required before
  # profile-contained child argument checks; exact fresh private profile
  # independently proves escaped crash-report subprocesses only when
  # they are their own new session leaders and start after the launch.
  seeds=dict(alive_known);seeds.update(launch_matches)
  if self.anchor or launch_matches or alive_known:
   lower=self.anchor['start'] if self.anchor else min((r['start']for r in seeds.values()),default=self.stage['start'])
   for pid,r in rows.items():
    if pid not in seeds and r['start']>=lower and r['pid']==r['sid']==r['pgid'] and r['sid']!=self.stage['sid'] and profile_args(pid,profile):
     seeds[pid]=r
  # Only own sessions/groups derived from exact anchored or descendant
  # identities; all signals still use individually reverified pidfds.
  groups={(r['sid'],r['pgid'])for r in seeds.values()if r['sid']!=self.stage['sid'] and r['pgid']!=self.stage['pgid']}
  owned=dict(seeds)
  changed=True
  while changed:
   changed=False
   for pid,r in rows.items():
    if pid in owned:continue
    parent=owned.get(r['ppid'])
    if (parent and r['start']>=parent['start']) or (r['sid'],r['pgid'])in groups:
     owned[pid]=r
     if r['sid']!=self.stage['sid'] and r['pgid']!=self.stage['pgid']:groups.add((r['sid'],r['pgid']))
     changed=True
  self.known.update(owned)
  return {pid:r for pid,r in owned.items()if r['state']!='Z'}
 def signal_exact(self,r,sig):
  pid=r['pid'];current=proc(pid)
  if not current or current['start']!=r['start']or current['state']=='Z':return
  try:
   fd=os.pidfd_open(pid)
  except ProcessLookupError:return
  except OSError as e:self.uncertain.append(f'exact pidfd open {pid}: {type(e).__name__}');return
  try:
   q=proc(pid)
   if not q or q['start']!=r['start']or q['state']=='Z':return
   signal.pidfd_send_signal(fd,sig);self.events.append({'pid':pid,'start':r['start'],'sid':r['sid'],'pgid':r['pgid'],'signal':sig.name})
  except ProcessLookupError:pass
  except OSError as e:self.uncertain.append(f'exact pidfd signal {pid}: {type(e).__name__}')
  finally:os.close(fd)
 def reap(self,deadline,stage_proc):
  """After grace signal only individually verified owned browser descendants.
  Stage launcher killed only after initially reaping, then rescan intent to
  catch any launch race prior to its exact exit. No profile deletion."""
  assert hasattr(os,'pidfd_open')and hasattr(signal,'pidfd_send_signal')
  grace=min(deadline-.5,time.monotonic()+1.5)
  while time.monotonic()<grace and (stage_proc.poll()is None or self.snap()):
   self.snap();time.sleep(.08)
  for r in self.snap().values():self.signal_exact(r,signal.SIGTERM)
  until=min(deadline-.5,time.monotonic()+1.0)
  while time.monotonic()<until and self.snap():time.sleep(.08)
  # Kill browser PIDs first, then exact Python stage; no broad kill.
  for r in self.snap().values():self.signal_exact(r,signal.SIGKILL)
  if stage_proc.poll()is None:
   self.signal_exact(self.stage,signal.SIGKILL)
   try:stage_proc.wait(timeout=max(.05,min(.5,deadline-time.monotonic())))
   except Exception:self.uncertain.append('stage exit not verified within bounded reap')
  # Intent committed before launch: rescan after stage exit catches Popen race.
  while time.monotonic()<deadline:
   r=self.snap()
   if not r and stage_proc.poll()is not None:
    # Two scans separated by short interval; stage cannot spawn after exit.
    time.sleep(.08)
    if not self.snap():break
   for x in r.values():self.signal_exact(x,signal.SIGKILL)
   time.sleep(.08)
  remaining=self.snap()
  return {'scope':'Exact run-owned bounded browser fail-safe, no process-name/group/port kill; original browser lifecycle remains primary.',
          'intent':self.intent,'anchor':self.anchor,'known_exact_identities':list(self.known.values()),
          'signals_sent':self.events,'remaining_verified_browser_pids':list(remaining),
          'stage_exit':stage_proc.poll(),'uncertainty':sorted(set(self.uncertain)),
          'browser_cleanup_verified':not remaining and stage_proc.poll()is not None and not self.uncertain}
