"""Isolated actual source-only ordinary GLTFLoader metadata capture. No render/merge."""
from pathlib import Path
import json,sys,time,shutil,tempfile,base64,subprocess,urllib.request,websocket,hashlib
D=Path(__file__).parent;cfg=json.load(open(D/'runtime-source-config.json'));src=Path(cfg['asset']);cfg['asset']=base64.b64encode(src.read_bytes()).decode();S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=Path(tempfile.mkdtemp(prefix='native-batch-source62-',dir='${ANIMAKE_CHROMIUM_CAPTURE_ROOT}'));(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><body><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script>'+ (D/'runtime-inspect.bundle.js').read_text()+'</script>')
t=time.monotonic();proc=subprocess.Popen(['/snap/bin/chromium','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--hide-scrollbars','--disable-background-networking','--disable-default-apps','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+str(p/'profile'),'--window-size=360,360','file://'+str(p/'page.html')],stdout=subprocess.DEVNULL,stderr=open(D/'runtime-source-chrome.log','w'))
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
 w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=60);counter=0
 def call(method,args=None):
    global counter
    counter+=1;w.send(json.dumps(dict(id=counter,method=method,params=args or {})))
    while True:
       z=json.loads(w.recv())
       if z.get('id')==counter:
          if 'error'in z:raise RuntimeError(z['error'])
          return z['result']
 for i in range(450):
    v=call('Runtime.evaluate',dict(expression='JSON.stringify({title:document.title,receipt:window.RECEIPT})',returnByValue=True));r=json.loads(v['result'].get('value','{}'))
    if r.get('receipt'):
       assert not r['receipt'].get('error'),r;break
    time.sleep(.4)
 else:raise RuntimeError('No actual native source-only receipt')
 q=r['receipt'];q.update(actualSourceGLBSHA256=S(src),actualSourceMetadataWallSeconds=time.monotonic()-t)
 with (D/'runtime-source-qualification.json').open('x')as f:f.write(json.dumps(q,indent=2)+'\n')
 print('actual ordinary source metadata',q['actualSourceOwnerCount'],len(q['actualGroups']),sum(v['actualRuntimeSourceAllVerified']for v in q['actualGroups']),q['actualSourceMetadataWallSeconds'])
 try:call('Browser.close')
 except Exception:pass
 w.close()
finally:
 try:proc.wait(timeout=5)
 except subprocess.TimeoutExpired:
    try:proc.terminate();proc.wait(timeout=5)
    except (PermissionError,subprocess.TimeoutExpired):pass
 if proc.poll()is not None:shutil.rmtree(p)
