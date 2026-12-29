"""Actual ordinary local GLTFLoader r179 readback, fixed source one GLB.
Reuse existing stock lifecycle exactly; adapt installed websockets sync interface
for its three websocket-client operations. No download or user's browser."""
import json,base64,hashlib,sys,time,types,signal
from pathlib import Path
from PIL import Image,ImageDraw
from websockets.sync.client import connect
D=Path(__file__).resolve().parent
def interrupted(signum,frame): raise KeyboardInterrupt("run-owned stock stage cap")
signal.signal(signal.SIGTERM,interrupted)
class Adapter:
 def __init__(self,url,timeout):
  self.w=connect(url,origin=None,open_timeout=timeout,close_timeout=3,max_size=64*1024**2,compression=None,proxy=None);self.timeout=timeout
 def send(self,x):return self.w.send(x)
 def recv(self):return self.w.recv(timeout=self.timeout)
 def close(self):return self.w.close()
sys.modules['websocket']=types.SimpleNamespace(create_connection=lambda url,timeout=20,suppress_origin=True:Adapter(url,timeout))
sys.path.insert(0,str(D/'tools/qa'))
from stock_browser import StockBrowser
from owned_stock_guard import write_launch_intent, write_launch_anchor
class GuardedStockBrowser(StockBrowser):
 def _run_owned_intent(self, profile): write_launch_intent(profile)
 def _run_owned_anchor(self): write_launch_anchor(self)
def H(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=json.loads((D/'evaluation-private/stock-expected.json').read_text())
assert H(D/'source.glb')==cfg['source_sha256']
cfg['asset']=base64.b64encode((D/'source.glb').read_bytes()).decode()
page=D/'evaluation-private'/'stock-page.html'
page.write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-support/q8_stock.bundle.js').read_text()+'</script>')
browser=GuardedStockBrowser(evidence_dir=D/'evaluation-private',startup_timeout=25,cleanup_timeout=12)
try:
 with browser:
  local=browser.stage_html(page)
  with browser.context() as ctx:
   p=ctx.page();p.goto(local.as_uri());p.wait_for("document.title==='READY'||document.title==='FAILED'",timeout=100)
   assert p.evaluate("document.title")== 'READY',p.evaluate("String(window.ERROR||'')")
   result=json.loads(p.evaluate("JSON.stringify(window.RECEIPT)"))
finally:
 if browser.cleanup_receipt is not None:(D/'stock-cleanup.json').write_text(json.dumps(browser.cleanup_receipt,indent=2,default=str)+'\n')
# Display actual source+candidate native stock crops only; no numerical rewrite.
boardrows=result.pop('boards');store=[]
for j,b in enumerate(boardrows):
 p=D/'evaluation-private'/f'stock-panel-{j:02d}.png';p.write_bytes(base64.b64decode(b.pop('png')));store.append({**b,'file':p.name,'sha256':H(p)})
result['actual_display_images']=store
result['actual_expected_config_sha256']=H(D/'evaluation-private/stock-expected.json')
result['all_native_cpu_reference_within_.05mm']=all(r['actualCpuReferenceMaxMm']<=.05 for r in result['states'])
result['native_expected_state_count']=len(cfg['states']);assert len(result['states'])==len(cfg['states'])
(D/'actual-stock-receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
from PIL import ImageFont
ids=list(dict.fromkeys(v['id']for v in store));W=320;board=Image.new('RGB',(W*3,(W+35)*len(ids)),(246,246,246));draw=ImageDraw.Draw(board)
try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
except:font=ImageFont.load_default()
for i,id in enumerate(ids):
 for j,arm in enumerate(('T','A','B')):
  v=next(v for v in store if v['id']==id and v['arm']==arm);x=j*W;y=i*(W+35);draw.text((x+6,y+4),v['label']+' '+arm,font=font,fill=(0,0,0));board.paste(Image.open(D/'evaluation-private'/v['file']),(x,y+35))
board.save(D/'actual-stock-source-A-B.jpg',quality=90)
print('stock',len(result['states']),result['all_native_cpu_reference_within_.05mm'],'max mm',max(s['actualCpuReferenceMaxMm']for s in result['states']),flush=True)
