import sys,json,time,urllib.request,base64
from pathlib import Path
import websocket
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);port=int((p/'profile/DevToolsActivePort').read_text().splitlines()[0]);tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'));tab=next(t for t in tabs if t['type']=='page'and t['url']==p.joinpath('page.html').as_uri());w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=90);i=0
def call(method,parameters=None):
 global i
 i+=1;w.send(json.dumps({'id':i,'method':method,'params':parameters or {}}))
 while True:
  a=json.loads(w.recv())
  if a.get('id')==i:
   if 'error'in a:raise RuntimeError(a['error'])
   return a['result']
call('Runtime.enable')
for k in range(150):
 val=call('Runtime.evaluate',{'expression':'JSON.stringify({title:document.title,res:window.RECEIPT,error:window.ERROR})','returnByValue':True});r=json.loads(val['result'].get('value','{}'));print(k,r.get('title'),flush=True)
 if r.get('title')=='READY':
  (D/'stock-native-receipt.json').write_text(json.dumps(r['res'],indent=2)+'\n');break
 if r.get('title')=='FAILED':
  (D/'stock-native-error.json').write_text(json.dumps(r,indent=2)+'\n');raise RuntimeError(r)
 time.sleep(1)
else:raise RuntimeError('actual native loader timeout')
v=call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':True,'clip':{'x':0,'y':0,'width':1140,'height':1425,'scale':1}});(D/'private-stock.png').write_bytes(base64.b64decode(v['data']))
try:call('Browser.close')
except Exception:pass
w.close()
