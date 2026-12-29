import json,time,sys,urllib.request,base64
from pathlib import Path
import websocket
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);profile=p/'profile'
port=int((profile/'DevToolsActivePort').read_text().splitlines()[0]);tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'));tab=next(t for t in tabs if t['type']=='page' and t['url']==p.joinpath('page.html').as_uri())
w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=45);counter=0
def call(method,params=None):
 global counter
 counter+=1;w.send(json.dumps({'id':counter,'method':method,'params':params or {}}))
 while True:
  r=json.loads(w.recv())
  if r.get('id')==counter:
   if 'error'in r:raise RuntimeError(r['error'])
   return r['result']
call('Runtime.enable')
for i in range(150):
 s=call('Runtime.evaluate',{'expression':'JSON.stringify({title:document.title,receipt:window.RECEIPT,error:window.ERROR})','returnByValue':True});v=json.loads(s['result'].get('value','{}'));print(i,v.get('title'),flush=True)
 if v.get('title')=='READY':
  (D/'stock-native-receipt.json').write_text(json.dumps(v['receipt'],indent=2)+'\n');break
 if v.get('title')=='FAILED':
  (D/'stock-native-error.json').write_text(json.dumps(v,indent=2)+'\n');raise RuntimeError(v)
 time.sleep(1)
else:raise RuntimeError('live actual native viewer timeout')
res=call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':True,'clip':{'x':0,'y':0,'width':1200,'height':1800,'scale':1}});(D/'private-stock.png').write_bytes(base64.b64decode(res['data']))
try:call('Browser.close')
except Exception:pass
w.close()
