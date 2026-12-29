import json,sys,time,urllib.request,base64,hashlib,re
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
for k in range(470):
 a=call('Runtime.evaluate',{'expression':'JSON.stringify({title:document.title,error:window.ERROR})','returnByValue':True});z=json.loads(a['result'].get('value','{}'));print(k,z.get('title'),flush=True)
 if z.get('title')=='READY':
  v=call('Runtime.evaluate',{'expression':'JSON.stringify(window.RECEIPT)','returnByValue':True});r=json.loads(v['result']['value']);out=D/'private-stock-panels';out.mkdir(exist_ok=True)
  for i,q in enumerate(r['boards']):
   b=base64.b64decode(q.pop('png'));nm=f'{i:02d}-{q["role"]}-{q["arm"]}-{q["mode"]}.png';(out/nm).write_bytes(b);q['file']=nm;q['raw_sha256']=hashlib.sha256(b).hexdigest()
  (D/'stock-native-receipt.json').write_text(json.dumps(r,indent=2)+'\n');break
 if z.get('title')=='FAILED':(D/'stock-native-error.json').write_text(json.dumps(z,indent=2)+'\n');raise RuntimeError(z)
 time.sleep(1)
else:raise RuntimeError('actual two-role stock renderer timeout')
try:call('Browser.close')
except Exception:pass
w.close()
