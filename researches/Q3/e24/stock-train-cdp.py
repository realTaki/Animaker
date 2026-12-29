from pathlib import Path
import sys,time,urllib.request,json,base64,hashlib
import websocket
import numpy as np
from PIL import Image
from scipy.ndimage import label
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);port=int((p/'cdp-profile/DevToolsActivePort').read_text().splitlines()[0]);tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'));tab=next(t for t in tabs if t['type']=='page' and t['url'].endswith('/page.html'));w=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=60);counter=0
def call(method,params=None):
 global counter
 counter+=1;w.send(json.dumps({'id':counter,'method':method,'params':params or {}}))
 while True:
  a=json.loads(w.recv())
  if a.get('id')==counter:
   if 'error'in a:raise RuntimeError(a['error'])
   return a['result']
def ev(ex):
 z=call('Runtime.evaluate',{'expression':ex,'returnByValue':True,'awaitPromise':True});return z['result'].get('value')
for t in range(120):
 v=ev('JSON.stringify({title:document.title,receipt:window.READY,error:window.ERROR})')
 if v:
  v=json.loads(v)
  if v.get('receipt'):break
  if v.get('title')=='FAILED':raise RuntimeError(v.get('error'))
 time.sleep(.5)
else:raise RuntimeError('stock viewer failed readiness')
start=time.monotonic();q=D/'training-original-renders-private';q.mkdir();receipt={'stock':v['receipt'],'frames':[],'matching_prior_qualification':[]}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k in range(192):
 x=ev(f'JSON.stringify(window.capture({k}))');a=json.loads(x)
 for j,mode in enumerate(['rgb','owner']):(q/f'{k:03d}-{mode}.png').write_bytes(base64.b64decode(a[j]))
 rgb=np.asarray(Image.open(q/f'{k:03d}-rgb.png').convert('RGB'));mask=np.asarray(Image.open(q/f'{k:03d}-owner.png').convert('RGB')).max(2)>240
 im=rgb.copy();im[mask]=(im[mask]*.50+np.array([30,160,219])*.50).astype('u1');Image.fromarray(im).save(q/f'{k:03d}-overlay.png');L,n=label(mask);yy=np.flatnonzero(mask.any(1));runs=[np.sum(np.diff(np.flatnonzero(mask[y]))>1)==0 for y in yy]
 receipt['frames'].append({'k':k,'actual_rgb_sha':sha(q/f'{k:03d}-rgb.png'),'actual_mask_sha':sha(q/f'{k:03d}-owner.png'),'visible_px':int(mask.sum()),'single_run_fraction':float(np.mean(runs))if runs else 0,'connected_visible_comp':int(n),'vertical_span':int(yy[-1]-yy[0]+1)if len(yy)else 0,'overlay_sha':sha(q/f'{k:03d}-overlay.png')})
 if k%16==0:
  old=D/'isolated-qualification-actual';match={mode:bool(np.array_equal(np.asarray(Image.open(old/f'{k:03d}-{mode}.png')),np.asarray(Image.open(q/f'{k:03d}-{mode}.png'))))for mode in ['rgb','owner']};assert all(match.values()),(k,match);receipt['matching_prior_qualification'].append({'k':k,**match})
  print(k,receipt['frames'][-1]['visible_px'],flush=True)
receipt['actual_capture_seconds']=time.monotonic()-start;(D/'training-capture-receipt-private.json').write_text(json.dumps(receipt,indent=2)+'\n');w.close()
