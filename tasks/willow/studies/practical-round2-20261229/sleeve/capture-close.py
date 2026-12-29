import argparse,base64,json,subprocess,tempfile,shutil,os
from pathlib import Path
D=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--model',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
cfg=json.loads((D/'sleeve/close-cameras.json').read_text());cfg['assets']={'new':base64.b64encode(a.model.read_bytes()).decode()}
snap=Path.home()/'snap/chromium/common';parent=snap if snap.is_dir() else Path.home()
with tempfile.TemporaryDirectory(dir=parent,prefix='willow-next-native-')as tmp:
 t=Path(tmp)
 subprocess.run([D/'node_modules/.bin/esbuild',D/'preflight/render.mjs','--bundle','--minify',f'--outfile={t}/tiles.js','--log-level=error'],check=True)
 (t/'page.html').write_text('<body><script>window.createImageBitmap=undefined;window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script src="tiles.js"></script>')
 browser=next(v for name in ('google-chrome','chromium','chromium-browser')if(v:=shutil.which(name)))
 cmd=[browser,f'--user-data-dir={t}/profile','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--enable-logging=stderr','--window-size=1600,1340','--hide-scrollbars','--virtual-time-budget=38000',f'--screenshot={t}/page.png',(t/'page.html').as_uri()]
 log=a.output.with_suffix('.log')
 with log.open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
 assert 'NATIVE_RECEIPT' in log.read_text()
 shutil.copyfile(t/'page.png',a.output)
