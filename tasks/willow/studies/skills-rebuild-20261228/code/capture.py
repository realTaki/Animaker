"""Stock native readback of exact new/old model with same prelocked cameras. Uses isolated headless Chromium."""
import argparse,base64,json,subprocess,tempfile,shutil,os
from pathlib import Path
D=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);a=p.parse_args()
R=a.repo;cfg=json.loads((D/'output/final-camera-roster.json').read_text());f={'new':D/'output/willow-rebuilt.glb','old':R/'dist/willow/willow-wardrobe.glb'}
cfg['assets']={k:base64.b64encode(v.read_bytes()).decode()for k,v in f.items()}
snap=Path.home()/'snap/chromium/common';parent=snap if snap.is_dir() else Path.home()
with tempfile.TemporaryDirectory(dir=parent,prefix='willow-native-')as tmp:
 t=Path(tmp)
 subprocess.run([D/'node_modules/.bin/esbuild',D/'code/render.mjs','--bundle','--minify',f'--outfile={t}/tiles.js','--log-level=error'],check=True)
 (t/'page.html').write_text('<body><script>window.createImageBitmap=undefined;window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script src="tiles.js"></script>')
 browser=next(v for name in ('google-chrome','chromium','chromium-browser')if(v:=shutil.which(name)))
 cmd=[browser,f'--user-data-dir={t}/profile','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--enable-logging=stderr','--window-size=960,3240','--hide-scrollbars','--virtual-time-budget=38000',f'--screenshot={t}/page.png',(t/'page.html').as_uri()]
 with open(D/'output/stock-render.log','w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
 assert 'NATIVE_RECEIPT' in (D/'output/stock-render.log').read_text()
 shutil.copyfile(t/'page.png',D/'output/stock-final.png')
