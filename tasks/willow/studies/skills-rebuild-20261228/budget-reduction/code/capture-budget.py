"""Replay only the new arm with ordinary GLTFLoader and original fixed camera roster."""
import argparse,base64,json,subprocess,tempfile,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--browser',default=None);a=p.parse_args()
D=Path(__file__).resolve().parents[1];O=D/'output';cfg=json.loads((O/'camera-roster.json').read_text())
cfg['assets']={'new':base64.b64encode((O/'willow-rebuilt.glb').read_bytes()).decode()}
snap=Path.home()/'snap/chromium/common';parent=snap if snap.is_dir() else Path.home()
browser=a.browser or next(v for name in ('chromium','google-chrome','chromium-browser')if(v:=shutil.which(name)))
with tempfile.TemporaryDirectory(dir=parent,prefix='willow-budget-replay-')as tmp:
 t=Path(tmp)
 subprocess.run([D/'node_modules/.bin/esbuild',D/'code/render.mjs','--bundle','--minify',f'--outfile={t}/tiles.js','--log-level=error'],check=True)
 (t/'page.html').write_text('<body><script>window.createImageBitmap=undefined;window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script src="tiles.js"></script>')
 cmd=[browser,f'--user-data-dir={t}/profile','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--enable-logging=stderr','--window-size=960,2040','--hide-scrollbars','--virtual-time-budget=26000',f'--screenshot={t}/page.png',(t/'page.html').as_uri()]
 with open(O/'stock.log','w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
 s=(O/'stock.log').read_text();i=s.index('NATIVE_RECEIPT ')+len('NATIVE_RECEIPT ');r,_=json.JSONDecoder().raw_decode(s[i:])
 assert r['new']['tri']==30312 and r['new']['mesh']==99
 (O/'native-loader-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
 shutil.copyfile(t/'page.png',O/'stock-budget.png')
