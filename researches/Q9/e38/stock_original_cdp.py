import sys,json,time,urllib.request
from pathlib import Path
import websocket
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);port=int((p/'profile/DevToolsActivePort').read_text().splitlines()[0]);tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'));tab=next(t for t in tabs if t['type']=='page'and t['url']==p.joinpath('page.html').as_uri());w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=25);i=0
def call(name,params=None):
 global i
 i+=1;w.send(json.dumps({'id':i,'method':name,'params':params or {}}))
 while True:
  r=json.loads(w.recv())
  if r.get('id')==i:
   if 'error'in r:raise RuntimeError(r['error'])
   return r['result']
call('Runtime.enable')
for k in range(45):
 v=call('Runtime.evaluate',{'expression':'JSON.stringify({title:document.title,receipt:window.RECEIPT,error:window.ERROR})','returnByValue':True});o=json.loads(v['result'].get('value','{}'));print(k,o.get('title'),flush=True)
 if o.get('title')=='READY':(D/'actual-stock-source-preflight.json').write_text(json.dumps(o['receipt'],indent=2)+'\n');break
 if o.get('title')=='FAILED':raise RuntimeError(o)
 time.sleep(1)
else:raise RuntimeError('source stock readiness fail')
try:call('Browser.close')
except Exception:pass
w.close()
