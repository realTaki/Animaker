import argparse,tempfile,subprocess,os,json,hashlib,base64,time
from pathlib import Path
P=Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('glb',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
src=(P/'study/view-bundle.js').read_text();cams=(P/'study/cameras.json').read_text();N=len(json.loads(cams));W,H=N*480,6*520
b=z.glb.read_bytes();sha=hashlib.sha256(b).hexdigest()
with tempfile.TemporaryDirectory(dir='/home/ubuntu/snap/chromium/common',prefix='pilot-qa62-')as p:
 d=Path(p);page=d/'page.html';page.write_text('<meta charset=utf-8><title>LOADING</title><body style="margin:0"><script type="application/json" id="cams">'+cams+'</script><script type="application/octet-stream" id="glb">'+base64.b64encode(b).decode()+'</script><script>'+src.replace('</script','<\\/script')+'</script>')
 cmd=['/snap/bin/chromium','--user-data-dir='+str(d/'profile'),'--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--window-size='+str(W)+','+str(H),'--hide-scrollbars','--remote-debugging-port=0','--remote-debugging-address=127.0.0.1','--disable-background-networking','--no-first-run',page.as_uri()]
 t=time.monotonic()
 with open(str(z.out)+'.log','wb')as log:
  proc=subprocess.Popen(cmd,stdout=log,stderr=log)
  try:subprocess.run(['node',str(P/'pilot-capture.mjs'),str(d/'profile'),str(z.out.resolve()),page.as_uri(),sha,str(W),str(H)],check=True,timeout=180)
  finally:
   if proc.poll()is None:proc.terminate();proc.wait(timeout=10)
 print('actual sha',sha,'seconds',time.monotonic()-t)
