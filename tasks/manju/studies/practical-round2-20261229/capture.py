"""One isolated local PHX native stock GLTFLoader capture. Config paths external.
No user desktop or external network."""
import sys,time,urllib.request,json,base64,subprocess,tempfile,shutil,os,hashlib
from pathlib import Path
import websocket
D=Path(__file__).parent;config=Path(sys.argv[1]);out=Path(sys.argv[2]);cfg=json.loads(config.read_text());assets=cfg['assets'];hashes={k:hashlib.sha256(Path(v).read_bytes()).hexdigest()for k,v in assets.items()};cfg['assets']={k:base64.b64encode(Path(v).read_bytes()).decode()for k,v in assets.items()}
p=Path(tempfile.mkdtemp(prefix='manju-practical2-',dir=__import__('os').path.expandvars('${BROWSER_WORK_DIR}'))); width=cfg['W']*cfg['cols'];height=cfg['H']*((len(cfg['views'])+cfg['cols']-1)//cfg['cols'])
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><body><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script>'+ (D/'viewer.bundle.js').read_text()+'</script>')
t=time.monotonic();proc=subprocess.Popen(['/snap/bin/chromium','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--hide-scrollbars','--disable-background-networking','--disable-default-apps','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+str(p/'profile'),'--window-size='+str(width)+','+str(height),'file://'+str(p/'page.html')],stdout=subprocess.DEVNULL,stderr=open(out.with_suffix('.chrome.log'),'w'))
try:
 for i in range(90):
  if (p/'profile/DevToolsActivePort').is_file():break
  if proc.poll()is not None:raise RuntimeError('browser exited')
  time.sleep(.3)
 port=int((p/'profile/DevToolsActivePort').read_text().splitlines()[0])
 for i in range(60):
  ts=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'));tab=next((x for x in ts if x['type']=='page'and x['url'].endswith('/page.html')),None)
  if tab:break
  time.sleep(.3)
 w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=45);counter=0
 def call(method,args=None):
  global counter
  counter+=1;w.send(json.dumps(dict(id=counter,method=method,params=args or {})))
  while True:
   rr=json.loads(w.recv())
   if rr.get('id')==counter:
    if 'error'in rr:raise RuntimeError(rr['error'])
    return rr['result']
 for i in range(180):
  v=call('Runtime.evaluate',dict(expression='JSON.stringify({title:document.title,receipt:window.RECEIPT})',returnByValue=True));r=json.loads(v['result'].get('value','{}'))
  if r.get('receipt'):
   assert not r['receipt'].get('error'),r
   break
  time.sleep(.5)
 else:raise RuntimeError('No native render receipt')
 rr=call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True,clip=dict(x=0,y=0,width=width,height=height,scale=1)));out.write_bytes(base64.b64decode(rr['data']))
 rec=r['receipt'];rec.update(inputSHA256=hashes,screenshotSHA256=hashlib.sha256(out.read_bytes()).hexdigest(),wallSeconds=time.monotonic()-t);out.with_suffix('.json').write_text(json.dumps(rec,indent=2)+'\n');print('native capture',out,rec['wallSeconds'],flush=True)
 try:call('Browser.close')
 except Exception:pass
 w.close()
finally:
 try:proc.wait(timeout=5)
 except subprocess.TimeoutExpired:
  try:proc.terminate();proc.wait(timeout=5)
  except (PermissionError,subprocess.TimeoutExpired):pass
 if proc.poll() is not None:shutil.rmtree(p)
