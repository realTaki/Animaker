"""Local isolated PHX standard GLTFLoader actual G-buffer capture, one run. Raw private only."""
import sys,time,urllib.request,json,base64,gzip,subprocess,tempfile,shutil,os,hashlib
from pathlib import Path
import numpy as np,websocket
D=Path(__file__).parent;config=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False);cfg=json.loads(config.read_text());assets=cfg['assets'];hashes={k:hashlib.sha256(Path(v).read_bytes()).hexdigest()for k,v in assets.items()};cfg['assets']={k:base64.b64encode(Path(v).read_bytes()).decode()for k,v in assets.items()}
p=Path(tempfile.mkdtemp(prefix='native-active-uv-precision62-',dir='ANIMAKE_LOCAL_PATHS/e86/p008'));S=cfg['fineResolution']
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><body><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script>'+ (D/'viewer.bundle.js').read_text()+'</script>')
t=time.monotonic();proc=subprocess.Popen(['/snap/bin/chromium','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--hide-scrollbars','--disable-background-networking','--disable-default-apps','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+str(p/'profile'),'--window-size='+str(S)+','+str(S),'file://'+str(p/'page.html')],stdout=subprocess.DEVNULL,stderr=open(out/'chrome.log','w'))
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
   q=json.loads(w.recv())
   if q.get('id')==counter:
    if 'error'in q:raise RuntimeError(q['error'])
    return q['result']
 for i in range(1800):
  v=call('Runtime.evaluate',dict(expression='JSON.stringify({title:document.title,receipt:window.RECEIPT,progress:window.PROGRESS})',returnByValue=True));r=json.loads(v['result'].get('value','{}'))
  if r.get('receipt'):
   assert not r['receipt'].get('error'),r;break
  time.sleep(.5)
 else:raise RuntimeError('No native render receipt')
 rec=r['receipt'];assert len(rec['records'])==sum(sum(c['role']==key.split('-')[0] for c in cfg['cases'])for key in cfg['qualityOrder']);frames={};uvfiles={}
 for i,row in enumerate(rec['records']):
  msg=call('Runtime.evaluate',dict(expression=f'JSON.stringify(window.FRAME_DATA[{i}])',returnByValue=True));d=json.loads(msg['result']['value']);assert d['id']==row['id'];a={}
  for k,v in d['frames'].items():
   raw=gzip.decompress(base64.b64decode(v['gzipBase64']));h=hashlib.sha256(raw).hexdigest();assert h==v['sha256']==row['actualGBufferHashes'][k]and len(raw)==v['uncompressedBytes']
   a[k]=np.frombuffer(raw,'<f4').reshape(-1,3).copy() if k=='world' else np.frombuffer(raw,'u1').reshape(S,S,4)[::-1].copy()
  f=out/(d['id']+'.npz');np.savez_compressed(f,**a);frames[d['id']]=hashlib.sha256(f.read_bytes()).hexdigest()
 for key in cfg['qualityOrder']:
  for meta in rec['roles'][key]['activeUV']:
   node=str(meta['nodeID']);msg=call('Runtime.evaluate',dict(expression=f'JSON.stringify(window.UV_DATA[{json.dumps(key)}][{json.dumps(node)}])',returnByValue=True));z=json.loads(msg['result']['value'])
   for typ,v in z.items():
    raw=gzip.decompress(base64.b64decode(v['gzipBase64']));h=hashlib.sha256(raw).hexdigest();assert h==v['sha256']==meta[typ+'Hash'] and len(raw)==v['uncompressedBytes']
    f=out/(key+'-UV-'+node+'-'+typ+'.bin');f.write_bytes(raw);uvfiles[f.name]=h
 rec.update(inputSHA256=hashes,actualFrameNPZSHA256=frames,actualLoadedUVFileSHA256=uvfiles,wallSeconds=time.monotonic()-t);(out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print('actual capture',out,len(frames),'frames wall',rec['wallSeconds'],flush=True)
 try:call('Browser.close')
 except Exception:pass
 w.close()
finally:
 try:proc.wait(timeout=5)
 except subprocess.TimeoutExpired:
  try:proc.terminate();proc.wait(timeout=5)
  except (PermissionError,subprocess.TimeoutExpired):pass
 if proc.poll() is not None:shutil.rmtree(p)
