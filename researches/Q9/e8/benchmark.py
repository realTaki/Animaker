"""Run only official pinned MCP, repeated CLI and batch on one actual native .blend.
The same exact edit_ops.py code defines every measured local edit.
"""
import argparse,os,sys,subprocess,json,time,threading,socket,hashlib,signal
from pathlib import Path
import psutil
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
class Peak:
 def __init__(self):
  self.pids=[];self.maxrss=0;self.samples=0;self.stop=threading.Event();self.worker=threading.Thread(target=self.loop,daemon=True);self.worker.start()
 def add(self,pid):self.pids.append(pid)
 def loop(self):
  while not self.stop.is_set():
   procs={}
   for pid in list(self.pids):
    try:
     p=psutil.Process(pid);procs[p.pid]=p
     for q in p.children(recursive=True):procs[q.pid]=q
    except psutil.Error:pass
   v=0
   for p in procs.values():
    try:v+=p.memory_info().rss
    except psutil.Error:pass
   if procs:self.samples+=1;self.maxrss=max(v,self.maxrss)
   self.stop.wait(.02)
 def finish(self):
  self.stop.set();self.worker.join();return {'sample_interval_seconds':.02,'sample_count':self.samples,'peak_process_tree_rss_bytes':self.maxrss}
def parse_tool(res):
 assert not res.get('isError'),res
 content=res.get('content',[]);assert content and content[0]['type']=='text',res
 x=json.loads(content[0]['text'])
 if x.get('status')!='ok':raise RuntimeError('official tool error: '+json.dumps(x))
 return x['result']
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--blender',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 root=a.root.resolve();out=a.out.resolve();out.mkdir(exist_ok=False);src=root/'baseline.blend';br=json.loads((root/'baseline-receipt.json').read_text());assert sha(src)==br['baseline_sha256']
 assert sha(a.blender)=='c5907a884f93fb077567b5fc68e6cc62d9fdc5f9e44641331c033ec17e986f17'
 assert subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()=='dbbf836ad4b1025f14a2b3b504c43903f39e0b04'
 sys.path.insert(0,str(a.upstream));from tests.mcp_client import MCPClient
 env=os.environ.copy();env.update({'HOME':str(root/'home'),'XDG_CONFIG_HOME':str(root/'home/.config'),'XDG_CACHE_HOME':str(root/'home/.cache'),'XDG_DATA_HOME':str(root/'home/.local/share'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','BLENDER_MCP_HOST':'127.0.0.1','BLENDER_MCP_PORT':'9876','BLENDER_PATH':str(a.blender),'PYTHONPATH':str(root/'runtime')+os.pathsep+str(a.upstream/'mcp')})
 # Port must be unused before any timed run; use actual documented local default.
 with socket.socket(socket.AF_INET,socket.SOCK_STREAM)as s:s.bind(('127.0.0.1',9876))
 common=[str(a.blender),'--online-mode','--background']
 edit_text=(root/'edit_ops.py').read_text()
 def cli(stages,inp,output,receipt,log):
  t=time.perf_counter();mon=Peak()
  with log.open('w')as f:
   q=subprocess.Popen([*common,str(inp),'--python-exit-code','19','-P',str(root/'cli_edit.py'),'--',str(root),json.dumps(stages),str(output),str(receipt)],env=env,stdout=f,stderr=subprocess.STDOUT,cwd=root)
   mon.add(q.pid);rc=q.wait(timeout=180)
  m=mon.finish();elapsed=time.perf_counter()-t
  if rc or not receipt.exists():raise RuntimeError(f'CLI {stages} failed {rc}; see {log.name}')
  r=json.loads(receipt.read_text());r.update({'external_seconds':elapsed,'memory':m,'stages':stages});return r
 def repeated(run):
  t=time.perf_counter();rec=[];final=run/'final.blend';inp=src
  for k in range(6):
   r=cli([k],inp,final,run/f'stage{k}.json',run/f'stage{k}.log');rec.append(r);inp=final
  return {'arm':'A','total_seconds':time.perf_counter()-t,'stages':rec,'peak_process_tree_rss_bytes':max(x['memory']['peak_process_tree_rss_bytes']for x in rec),'output_sha256':sha(final),'output_bytes':final.stat().st_size}
 def batch(run):
  final=run/'final.blend';t=time.perf_counter();r=cli(list(range(6)),src,final,run/'batch.json',run/'batch.log')
  return {'arm':'B','total_seconds':time.perf_counter()-t,'stages':[r],'peak_process_tree_rss_bytes':r['memory']['peak_process_tree_rss_bytes'],'output_sha256':sha(final),'output_bytes':final.stat().st_size}
 def persistent(run):
  final=run/'final.blend';t=time.perf_counter();mon=Peak();client=None;proc=None;responses=[]
  try:
   with (run/'blender-server.log').open('w')as log:
    proc=subprocess.Popen([*common,str(src),'--command','blender_mcp','--host','127.0.0.1','--port','9876'],env=env,stdout=log,stderr=subprocess.STDOUT,cwd=root)
    mon.add(proc.pid)
    deadline=time.monotonic()+60
    while True:
     if proc.poll() is not None:raise RuntimeError('official Blender server exited before ready')
     try:
      with socket.create_connection(('127.0.0.1',9876),timeout=.2):pass
      break
     except OSError:
      if time.monotonic()>=deadline:raise RuntimeError('official local Blender MCP port not ready in 60s')
      time.sleep(.05)
    server_ready=time.perf_counter()-t
    # Official server entry point, actual MCP/stdio handshake and tool calls.
    client=MCPClient([sys.executable,'-c','from blmcp import main; raise SystemExit(main())','--transport','stdio'],env=env)
    mon.add(client._proc.pid)
    init=client.initialize();names=client.list_tools();assert 'execute_blender_code'in names
    startup=time.perf_counter()-t
    for stage in range(6):
     t0=time.perf_counter();raw=client.call_tool('execute_blender_code',{'code':edit_text+'\nresult=perform('+str(stage)+')\n'});elapsed=time.perf_counter()-t0
     res=parse_tool(raw);responses.append({'stage':stage,'external_response_seconds':elapsed,'receipt':res});write(run/f'stage{stage}.json',raw)
    t0=time.perf_counter();raw=client.call_tool('execute_blender_code',{'code':edit_text+'\nresult=save_result('+repr(str(final))+')\n'});sv_elapsed=time.perf_counter()-t0
    saved=parse_tool(raw);write(run/'save.json',raw);assert final.exists()
    # Include actual closure of both official processes in end-to-end time.
    client.close();client=None;proc.send_signal(signal.SIGINT)
    try:proc.wait(timeout=15)
    except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=10)
    stopped_rc=proc.returncode;proc=None
   m=mon.finish();return {'arm':'C','total_seconds':time.perf_counter()-t,'server_ready_seconds':server_ready,'startup_and_handshake_seconds':startup,'server_info':init.get('serverInfo'),'official_tool_count':len(names),'tools':names,'stages':responses,'save_call_seconds':sv_elapsed,'save_receipt':saved,'server_exit_code':stopped_rc,'memory':m,'peak_process_tree_rss_bytes':m['peak_process_tree_rss_bytes'],'output_sha256':sha(final),'output_bytes':final.stat().st_size}
  finally:
   if client is not None:client.close()
   if proc is not None and proc.poll() is None:
    proc.send_signal(signal.SIGINT)
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
   if mon.worker.is_alive():mon.finish()
 rows=[];order=[['A','B','C'],['B','C','A'],['C','A','B']]
 for rep,arms in enumerate(order,1):
  for arm in arms:
   run=out/f'{arm}{rep}';run.mkdir()
   try:r={'repeat':rep,**{'A':repeated,'B':batch,'C':persistent}[arm](run)}
   except Exception as e:
    err={'repeat':rep,'arm':arm,'error_type':type(e).__name__,'error':str(e),'completed':rows};write(out/'failure.json',err);raise
   rows.append(r);write(run/'receipt.json',r);write(out/'timing-partial.json',rows);print(arm,rep,'seconds',r['total_seconds'],'peakMB',r['peak_process_tree_rss_bytes']/1e6,flush=True)
 write(out/'timing.json',{'baseline_sha256':br['baseline_sha256'],'edit_source_sha256':sha(root/'edit_ops.py'),'order':order,'rows':rows})
 write(out/'candidate-freeze.json',{'baseline_sha256':br['baseline_sha256'],'protocol_sha256':sha(root/'protocol.md'),'timing_sha256':sha(out/'timing.json'),'files':{f"{r['arm']}{r['repeat']}/final.blend":r['output_sha256']for r in rows}})
 print('FROZEN',sha(out/'candidate-freeze.json'),flush=True)
if __name__=='__main__':main()
