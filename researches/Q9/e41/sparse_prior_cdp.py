import json,sys,time,urllib.request
from pathlib import Path
import websocket
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);port=int((p/'profile/DevToolsActivePort').read_text().splitlines()[0]);tab=next(t for t in json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'))if t['type']=='page'and t['url']==p.joinpath('page.html').as_uri());w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=30);i=0
def call(method,params=None):
 global i
 i+=1;w.send(json.dumps({'id':i,'method':method,'params':params or {}}))
 while True:
  r=json.loads(w.recv())
  if r.get('id')==i:
   if 'error'in r:raise RuntimeError(r['error'])
   return r['result']
call('Runtime.enable')
for k in range(90):
 a=call('Runtime.evaluate',{'expression':'JSON.stringify({title:document.title,receipt:window.RECEIPT,error:window.ERROR})','returnByValue':True});r=json.loads(a['result'].get('value','{}'));print(k,r.get('title'),flush=True)
 if r.get('title')=='READY':(D/'prior-sparse-runtime-actual.json').write_text(json.dumps(r['receipt'],indent=2)+'\n');break
 if r.get('title')=='FAILED':raise RuntimeError(r)
 time.sleep(1)
else:raise RuntimeError('prior actual sparse readback timeout')
try:call('Browser.close')
except Exception:pass
w.close()
