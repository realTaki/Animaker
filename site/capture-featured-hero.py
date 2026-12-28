from pathlib import Path
import argparse,base64,json,subprocess,tempfile,shutil,hashlib,re
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--role',choices=['manju','willow'],required=True);a=p.parse_args();R=a.repo.resolve();o=a.out.resolve();o.mkdir(exist_ok=True,parents=True)
role=a.role
model=R/('tasks/manju/studies/skills-rebuild-20261228/manju-rebuild.glb' if role=='manju' else 'tasks/willow/studies/skills-rebuild-20261228/output/willow-rebuilt.glb')
driver=R/'tasks/willow/studies/skills-rebuild-20261228/code/render.mjs'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(model)==('f0bdb9c45d722cc6333d8211ef24bb41a090a807d85f3791aae7cc9e5ddd77dc' if role=='manju'else'633d6b50db42d0642c54d3b925ca1d341a1e6b4d6abea1cecd485e031526b35f')
angles=[35]if role=='manju'else[0,35]
cfg={'tw':800,'th':800,'cols':len(angles),'rows':1,'tiles':[{'key':'selected','yaw':i,'look':'paint','target':[0,1.39 if role=='manju'else 1.405,0],'half':.34 if role=='manju'else .43}for i in angles]}
u={**cfg,'assets':{'selected':base64.b64encode(model.read_bytes()).decode()}}
browser=next(v for x in ('google-chrome','chromium','chromium-browser')if(v:=shutil.which(x)))
parent=Path.home()/'snap/chromium/common'
if not parent.is_dir():parent=Path.home()
with tempfile.TemporaryDirectory(dir=parent,prefix='animake-home-selected-') as tmp:
 t=Path(tmp)
 subprocess.run([R/'node_modules/.bin/esbuild',driver,'--bundle','--minify',f'--outfile={t}/tiles.js','--log-level=error'],check=True)
 (t/'page.html').write_text('<body><script>window.createImageBitmap=undefined;window.CFG='+json.dumps(u,separators=(',',':'))+'</script><script src="tiles.js"></script>')
 cmd=[browser,f'--user-data-dir={t}/profile','--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl','--enable-logging=stderr',f'--window-size={800*len(angles)},800','--hide-scrollbars','--virtual-time-budget=28000',f'--screenshot={t}/page.png',(t/'page.html').as_uri()]
 q=subprocess.run(cmd,capture_output=True,text=True,timeout=120,check=True)
 log=q.stdout+q.stderr;match=re.search(r'NATIVE_RECEIPT (\{.*?\})(?:"[,)]|\n)',log)
 if not match:print(log[-2500:]);raise RuntimeError('native reload receipt missing')
 stats=json.loads(match.group(1));assert stats['selected']['tri']==(43002 if role=='manju'else 43754) and stats['selected']['mesh']==(85 if role=='manju'else 99)
 im=Image.open(t/'page.png').convert('RGB');assert im.size==(800*len(angles),800),im.size
 im.crop((800*(len(angles)-1),0,800*len(angles),800)).save(o/f'{role}-featured-35.webp','WEBP',quality=92,method=6)
 receipt={'schemaVersion':1,'sourceModelSHA256':sha(model),'sourceRendererSHA256':sha(driver),'framing':cfg,'runtime':subprocess.check_output([browser,'--version'],text=True).strip(),'actualLoaderReceipt':stats,'rawCaptureSHA256':sha(t/'page.png'),'heroSHA256':sha(o/f'{role}-featured-35.webp'),'scope':'Presentation only; exact native current WIP geometry and stock WebGL renderer. No new modeling/art evidence.'}
 (o/f'{role}-featured-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
