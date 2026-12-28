import argparse,tempfile,subprocess,time,hashlib,base64
from pathlib import Path
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('glb',type=Path);p.add_argument('out',type=Path);p.add_argument('--bundle',type=Path,required=True);z=p.parse_args()
src=z.bundle.read_text();b=z.glb.read_bytes();sha=hashlib.sha256(b).hexdigest();W,H=1200,2080
with tempfile.TemporaryDirectory(dir='/home/ubuntu/snap/chromium/common',prefix='pilot-lash-q4-')as t:
 d=Path(t);page=d/'page.html';page.write_text('<meta charset=utf-8><title>LOADING</title><body style="margin:0"><script type="application/octet-stream" id="glb">'+base64.b64encode(b).decode()+'</script><script>'+src.replace('</script','<\\/script')+'</script>')
 cmd=['/snap/bin/chromium','--user-data-dir='+str(d/'profile'),'--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--window-size='+str(W)+','+str(H),'--hide-scrollbars','--remote-debugging-port=0','--remote-debugging-address=127.0.0.1','--disable-background-networking','--no-first-run',page.as_uri()]
 with open(str(z.out)+'.log','wb')as log:
  proc=subprocess.Popen(cmd,stdout=log,stderr=log)
  try:subprocess.run(['node',str(P/'capture.mjs'),str(d/'profile'),str(z.out.resolve()),page.as_uri(),sha,str(W),str(H)],check=True,timeout=180)
  finally:
   if proc.poll()is None:proc.terminate();proc.wait(timeout=10)
