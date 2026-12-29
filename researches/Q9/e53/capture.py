"""One persistent actual render-only candidate, freeze receipt before providing any held poses."""
from pathlib import Path
import json,time,urllib.request,base64,gzip,subprocess,tempfile,shutil,hashlib,numpy as np,websocket
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (D/'prereg.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert S(D/p)==h
for f in ['candidate-receipt.json','candidate-freeze.sha256','held-render']:
 assert not (D/f).exists()
config=json.load(open(D/'candidate-config.json'));source=Path(config['asset']);assert S(source)=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
config['asset']=base64.b64encode(source.read_bytes()).decode();p=Path(tempfile.mkdtemp(prefix='native-batch-study62-',dir='${ANIMAKE_CHROMIUM_CAPTURE_ROOT}'))
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><body><script>window.CFG='+json.dumps(config,separators=(',',':'))+'</script><script>'+ (D/'runtime-study.bundle.js').read_text()+'</script>')
t=time.monotonic();proc=subprocess.Popen(['/snap/bin/chromium','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--hide-scrollbars','--disable-background-networking','--disable-default-apps','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+str(p/'profile'),'--window-size=360,360','file://'+str(p/'page.html')],stdout=subprocess.DEVNULL,stderr=open(D/'chrome.log','w'))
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
 def wait(key,limit):
    for i in range(limit):
       v=call('Runtime.evaluate',dict(expression='JSON.stringify({title:document.title,payload:window.'+key+',progress:window.PROGRESS})',returnByValue=True));r=json.loads(v['result'].get('value','{}'))
       if r.get('payload'):
          assert not r['payload'].get('error'),r;return r['payload']
       time.sleep(.4)
    raise RuntimeError('No native receipt '+key)
 candidate=wait('CANDIDATE',750)
 candidate.update(actualOriginalSourceSHA256=S(source),actualPreregSHA256=S(D/'prereg.sha256'),actualRuntimeSourceQualificationSHA256=S(D/'runtime-source-qualification.json'),actualRuntimeBundleSHA256=S(D/'runtime-study.bundle.js'),actualCandidateCaptureBeforeHeldWallSeconds=time.monotonic()-t)
 assert candidate['actualSourceOwnerCount']==215 and candidate['actualNativeSourceV']==183038 and candidate['actualSourceT']==326632 and candidate['actualGroupCount']==24 and candidate['actualGroupedOwners']==184 and candidate['actualProspectiveStockDrawCount']==55
 with (D/'candidate-receipt.json').open('x')as f:f.write(json.dumps(candidate,indent=2)+'\n')
 with (D/'candidate-freeze.sha256').open('x')as f:f.write(''.join(f'{S(D/n)}  {n}\n'for n in ['prereg.sha256','runtime-source-qualification.json','candidate-config.json','candidate-receipt.json','runtime-study.bundle.js']))
 from datetime import datetime,timezone
 with (D/'candidate-freeze.utc').open('x')as f:f.write(datetime.now(timezone.utc).isoformat()+'\n')
 print('actual B frozen',S(D/'candidate-freeze.sha256'),S(D/'candidate-receipt.json'),candidate['actualGroupedOwners'],candidate['actualAdditionalBatchAttributeAndIndexBytes'],flush=True)
 # Held roster bytes not even read by candidate creation or supplied to browser until complete actual B receipt frozen.
 held=json.load(open(D/'held-config.json'));held['candidateReceiptSHA256']=S(D/'candidate-receipt.json');held['candidateFreezeSHA256']=S(D/'candidate-freeze.sha256');O=D/'held-render';O.mkdir(exist_ok=False)
 expr='window.runHeld('+json.dumps(held,separators=(',',':'))+').catch(e=>{window.RECEIPT={error:String(e),stack:e.stack};document.title="FAILED"});void 0'
 call('Runtime.evaluate',dict(expression=expr,returnByValue=True));r=wait('RECEIPT',1200)
 assert len(r['records'])==2*len(held['cases'])and len(r['warmTimings'])==2*2*len(held['cases'])and r['actualCandidateFreezeSHA256']==held['candidateFreezeSHA256']
 frames={};S0=held['resolution']
 for i,row in enumerate(r['records']):
    m=call('Runtime.evaluate',dict(expression=f'JSON.stringify(window.FRAME_DATA[{i}])',returnByValue=True));z=json.loads(m['result']['value']);assert z['id']==row['id'];a={}
    for k,v in z['frames'].items():
       raw=gzip.decompress(base64.b64decode(v['gzipBase64']));assert hashlib.sha256(raw).hexdigest()==v['sha256']==row['actualGBufferHashes'][k]and len(raw)==v['uncompressedBytes']
       a[k]=np.frombuffer(raw,'<f4').reshape(-1,3).copy()if k=='world'else np.frombuffer(raw,'u1').reshape(S0,S0,4)[::-1].copy()
    f=O/(z['id']+'.npz');np.savez_compressed(f,**a);frames[z['id']]=S(f)
 r.update(actualSourceSHA256=S(source),actualCandidateReceiptSHA256=S(D/'candidate-receipt.json'),actualFrameNPZSHA256=frames,actualCaptureAndBuildWallSeconds=time.monotonic()-t)
 (O/'receipt.json').write_text(json.dumps(r,indent=2)+'\n');print('actual held native captures',len(frames),r['actualCaptureAndBuildWallSeconds'],flush=True)
 try:call('Browser.close')
 except Exception:pass
 w.close()
finally:
 try:proc.wait(timeout=5)
 except subprocess.TimeoutExpired:
    try:proc.terminate();proc.wait(timeout=5)
    except (PermissionError,subprocess.TimeoutExpired):pass
 if proc.poll()is not None:shutil.rmtree(p)
