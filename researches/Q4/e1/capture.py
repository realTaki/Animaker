from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import argparse,base64,hashlib,json,mimetypes,sys
from urllib.parse import unquote,urlparse
from playwright.sync_api import sync_playwright
from evaluate import EXPECTED
CAMERAS=[(17,18,[-.4,.8,.8]),(-37,-17,[.5,.8,.3]),(73,12,[-.6,.75,.5]),(-67,-23,[.4,.5,.9])]
WEIGHTS=[0.,(10+.37)/17,1.]
def h(x):return hashlib.sha256(x).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 for k in ('r192','r193','r194','three','out'):ap.add_argument('--'+k,required=True,type=Path)
 ap.add_argument('--chromium',default='/usr/bin/chromium');a=ap.parse_args()
 paths={k:getattr(a,k.lower()).resolve() for k in EXPECTED}
 for k,f in paths.items():assert h(f.read_bytes())==EXPECTED[k]
 here=Path(__file__).resolve().parent
 three=a.three.resolve()
 assert json.loads((three/'package.json').read_text())['version']=='0.179.1'
 class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
   r=unquote(urlparse(self.path).path)
   if r.startswith('/assets/') and r.removeprefix('/assets/') in paths:f=paths[r.removeprefix('/assets/')]
   elif r in ['/','/viewer.html','/viewer.mjs']:f=here/('viewer.html' if r=='/' else r[1:])
   elif r.startswith('/three/'):
    f=(three/r.removeprefix('/three/')).resolve()
    if not f.is_relative_to(three):self.send_error(403);return
   else:self.send_error(404);return
   data=f.read_bytes();self.send_response(200)
   self.send_header('Content-Type','application/javascript' if f.suffix in ['.js','.mjs'] else mimetypes.guess_type(f)[0] or 'application/octet-stream')
   self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
  def log_message(self,*args):pass
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler);Thread(target=server.serve_forever,daemon=True).start()
 url=f'http://127.0.0.1:{server.server_port}'
 a.out.mkdir(parents=True,exist_ok=False)
 errors=[];external=[];receipts={}
 with sync_playwright() as pw:
  browser=pw.chromium.launch(executable_path=a.chromium,headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
  page=browser.new_page(viewport={'width':400,'height':400})
  page.on('pageerror',lambda x:errors.append(str(x)))
  page.on('request',lambda x:external.append(x.url) if x.url.startswith('http') and not x.url.startswith(url+'/') else None)
  page.goto(url,wait_until='domcontentloaded');page.wait_for_function("document.title==='READY'",timeout=120000)
  for arm in ['R192','R193','R194','R194_oldD']:
   r=page.evaluate('arm=>window.loadArm(arm)',arm);assert r['sourceSHA']==EXPECTED[r['actual']]
   r['views']=[]
   for vi,(yaw,pitch,light) in enumerate(CAMERAS):
    for wi,w in enumerate(WEIGHTS):
     z=page.evaluate('args=>window.capture(...args)',[w,yaw,pitch,light]);png=base64.b64decode(z.pop('image').split(',')[1])
     name=f'{arm}-v{vi}-w{wi}.png';(a.out/name).write_bytes(png);z['png']=name;z['sha256']=h(png);r['views'].append(z)
   receipts[arm]=r;print(arm,r['sourceSHA'],r['positionSHA'],r['morphSHA'],len(r['views']),flush=True)
  browser.close()
 assert not errors and not external,(errors,external)
 server.shutdown()
 (a.out/'capture-receipt.json').write_text(json.dumps({'renderer':'stock Three r179.1 GLTFLoader','external_requests':external,'page_errors':errors,'arms':receipts},indent=2))
if __name__=='__main__':main()
