"""Actual local blank-page browser lifecycle integration smoke only, no GLTF or source data."""
import sys,types,subprocess,time,json,hashlib,shutil
from pathlib import Path
from websockets.sync.client import connect
from owned_stock_guard import D,OwnedStockGuard,write_launch_intent,write_launch_anchor
class Adapter:
 def __init__(self,url,timeout):
  self.w=connect(url,origin=None,open_timeout=timeout,close_timeout=3,max_size=64*1024**2,compression=None,proxy=None);self.timeout=timeout
 def send(self,x):return self.w.send(x)
 def recv(self):return self.w.recv(timeout=self.timeout)
 def close(self):return self.w.close()
def child(root):
 sys.modules['websocket']=types.SimpleNamespace(create_connection=lambda url,timeout=20,suppress_origin=True:Adapter(url,timeout))
 sys.path.insert(0,str(root/'tools/qa'))
 from stock_browser import StockBrowser
 class Guarded(StockBrowser):
  def _run_owned_intent(self,profile):write_launch_intent(profile,root)
  def _run_owned_anchor(self):write_launch_anchor(self,root)
 b=Guarded(evidence_dir=root,startup_timeout=10,cleanup_timeout=6)
 try:
  with b:
   local=b.stage_html(root/'blank.html')
   with b.context()as ctx:
    p=ctx.page();p.goto(local.as_uri());p.wait_for("document.title==='Q8 guard smoke'",timeout=5)
 finally:
  if b.cleanup_receipt:(root/'cleanup.json').write_text(json.dumps(b.cleanup_receipt,indent=2)+'\n')
 assert b.cleanup_receipt['scratch_removed'] and not b.cleanup_receipt['cleanup_errors']
if len(sys.argv)>1:child(Path(sys.argv[1]));sys.exit()
root=D/'guard-blank-browser-smoke';root.mkdir(exist_ok=False)
(root/'tools/qa').mkdir(parents=True)
shutil.copy2(D/'tools/qa/stock_browser.py',root/'tools/qa/stock_browser.py')
(root/'blank.html').write_text('<!doctype html><title>Q8 guard smoke</title><p>local blank lifecycle test only</p>')
t=time.monotonic();p=subprocess.Popen([sys.executable,__file__,str(root)],stdout=(root/'child.log').open('x'),stderr=subprocess.STDOUT)
g=OwnedStockGuard(p.pid,root)
deadline=t+24
while p.poll()is None and time.monotonic()<deadline-8:
 g.snap();time.sleep(.12)
fallback=None
if p.poll()is None:p.terminate();fallback=g.reap(deadline,p)
else:
 if g.snap():fallback=g.reap(deadline,p)
receipt={'scope':'Real local blank browser lifecycle compatibility test, no source geometry or held/candidate/training.','returncode':p.poll(),'wall_s':time.monotonic()-t,'launch_intent':g.intent,'launch_anchor':g.anchor,'remaining_verified_browser_pids':list(g.snap()),'parent_reap':fallback,'uncertainty':g.uncertain}
if (root/'cleanup.json').is_file():receipt['stock_cleanup']=json.loads((root/'cleanup.json').read_text())
receipt['qualified']=bool(p.returncode==0 and g.intent and g.anchor and not receipt['remaining_verified_browser_pids']and not g.uncertain and receipt.get('stock_cleanup',{}).get('scratch_removed') and not receipt.get('stock_cleanup',{}).get('cleanup_errors'))
(D/'guard-blank-browser-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('blank browser lifecycle',receipt['qualified'],'wall',receipt['wall_s'],'remaining',receipt['remaining_verified_browser_pids'])
if not receipt['qualified']:sys.exit(1)
