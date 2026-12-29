"""Read only own headless viewer via loopback, capture once receipt ready."""
import sys,time,urllib.request,json,base64
from pathlib import Path
import websocket
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);a=(p/'cdp-profile/DevToolsActivePort').read_text().splitlines();port=int(a[0])
tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'));tab=next(t for t in tabs if t['type']=='page' and t['url'].endswith('/page.html'))
w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=30);counter=0
def call(method,params=None):
 global counter
 counter+=1;w.send(json.dumps({'id':counter,'method':method,'params':params or {}}))
 while True:
  r=json.loads(w.recv())
  if r.get('id')==counter:
   if 'error'in r:raise RuntimeError(r['error'])
   return r['result']
call('Runtime.enable')
for i in range(90):
 s=call('Runtime.evaluate',{'expression':'JSON.stringify({title:document.title,receipt:window.RECEIPT,canvas:!!document.querySelector("canvas")})','returnByValue':True})
 val=json.loads(s['result'].get('value','{}'));print(i,val.get('title'),val.get('canvas'),bool(val.get('receipt')),flush=True)
 if val.get('receipt'):
  (D/'stock-native-receipt-private.json').write_text(json.dumps(val['receipt'],indent=2)+'\n');break
 if val.get('title')=='FAILED':raise RuntimeError(val)
 time.sleep(1)
else:raise RuntimeError('No receipt from actual standard GLTFLoader')
res=call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':True,'clip':{'x':0,'y':0,'width':960,'height':960,'scale':1}});(D/'stock-private.png').write_bytes(base64.b64decode(res['data']))
w.close()
