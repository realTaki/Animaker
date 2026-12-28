from pathlib import Path
import argparse,base64,hashlib,json,subprocess,os,time,tempfile,shutil
P=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--head',type=Path,required=True);ap.add_argument('--rig',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--node-modules',type=Path,required=True);ap.add_argument('--chromium',default='chromium');ap.add_argument('--chrome-root',type=Path,required=True);a=ap.parse_args()
 cfg=json.loads((P/'config.json').read_text());assert sha(a.head)==cfg['input']['headSha256'] and sha(a.rig)==cfg['input']['rigSha256'];assert json.loads((a.node_modules/'three/package.json').read_text())['version']==cfg['stockThreeVersion']
 out=a.out.resolve();env=os.environ.copy();env['NODE_PATH']=str(a.node_modules.resolve());bundled=out/'stock-bundle.js'
 subprocess.run([str((a.node_modules/'.bin/esbuild').resolve()),str(P/'stock.mjs'),'--bundle','--platform=browser','--format=iife','--outfile='+str(bundled)],env=env,check=True)
 src=bundled.read_text();cams=(out/'cameras.json').read_text();records={}
 def browser(label,old,new,rig):
  # Snap sandbox requires a distinct own profile and self-contained page under its common dir.
  with tempfile.TemporaryDirectory(dir=a.chrome_root,prefix='q9e4-isolated-') as d:
   d=Path(d);page=d/'page.html';payload=lambda p:base64.b64encode(Path(p).read_bytes()).decode('ascii')
   page.write_text("<!doctype html><meta charset=utf-8><title>LOADING</title><style>html,body{margin:0;overflow:hidden}</style><body data-rig='"+rig+"'><script type='application/json' id='cfg'>"+json.dumps(cfg)+"</script><script type='application/json' id='cams'>"+cams+"</script><script type='application/octet-stream' id='old'>"+payload(old)+"</script><script type='application/octet-stream' id='new'>"+payload(new)+"</script><script>"+src.replace('</script','<\\/script')+"</script>")
   W=280*8;H=350*4;t=time.perf_counter()
   cmd=[a.chromium,'--user-data-dir='+str(d/'profile'),'--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--window-size='+str(W)+','+str(H),'--hide-scrollbars','--remote-debugging-port=0','--remote-debugging-address=127.0.0.1','--no-first-run','--disable-background-networking',page.as_uri()]
   with (out/f'stock-{label}-chrome.log').open('wb') as log:
    proc=subprocess.Popen(cmd,stdout=log,stderr=log)
    try:subprocess.run(['node',str(P/'capture.mjs'),str(d/'profile'),str(out),page.as_uri(),str(W),str(H),sha(old),sha(new),rig],check=True,timeout=200)
    finally:
     if proc.poll() is None:
      proc.terminate()
      try:proc.wait(timeout=10)
      except subprocess.TimeoutExpired:proc.kill();proc.wait()
   records[label]={'coldBrowserSeconds':time.perf_counter()-t,'input':sha(old),'output':sha(new)}
 browser('head',a.head,out/'head-direct-export.glb','no')
 if (out/'rig-direct-export.glb').exists():browser('rig',a.rig,out/'rig-direct-export.glb','yes')
 (out/'stock-run-receipt.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
