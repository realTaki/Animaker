import sys,json,time,urllib.request,base64
from pathlib import Path
import websocket
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);port=int((p/'profile/DevToolsActivePort').read_text().splitlines()[0]);tab=next(t for t in json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'))if t['type']=='page'and t['url']==p.joinpath('page.html').as_uri());w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=45);i=0
def call(method,params=None):
 global i
 i+=1;w.send(json.dumps({'id':i,'method':method,'params':params or {}}))
 while True:
  r=json.loads(w.recv())
  if r.get('id')==i:
   if 'error'in r:raise RuntimeError(r['error'])
   return r['result']
call('Runtime.enable')
for k in range(150):
 val=call('Runtime.evaluate',{'expression':'JSON.stringify({title:document.title,result:window.RECEIPT,error:window.ERROR})','returnByValue':True});r=json.loads(val['result'].get('value','{}'));print(k,r.get('title'),flush=True)
 if r.get('title')=='READY':(D/'stock-native-receipt.json').write_text(json.dumps(r['result'],indent=2)+'\n');break
 if r.get('title')=='FAILED':(D/'stock-native-error.json').write_text(json.dumps(r,indent=2)+'\n');raise RuntimeError(r)
 time.sleep(1)
else:raise RuntimeError('native actual stock timeout')
res=call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':True,'clip':{'x':0,'y':0,'width':900,'height':1200,'scale':1}});(D/'private-stock.png').write_bytes(base64.b64decode(res['data']))
try:call('Browser.close')
except Exception:pass
w.close()
