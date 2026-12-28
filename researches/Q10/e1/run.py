#!/usr/bin/env python3
"""Replay the original Willow fixed-surface pigment experiment (Q10/e1).
No model generation substitute, no new fitting after frozen portability.
Requires exact historical role source crops or an exact role replay output.
Prepare ordinary local GLTFLoader pages; optionally capture with explicitly
provided local Chromium. Raw generated model/source evidence stays private.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,shutil,base64,tempfile
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_mutually_exclusive_group(required=True);s.add_argument('--source-crops',type=Path);s.add_argument('--role-output',type=Path,help='Exact role output from tasks/willow/studies/semantic-face-patch/run.py');s.add_argument('--evaluate-existing',type=Path,help='Existing output with captured two actual PNGs, no new fit')
 p.add_argument('--out',type=Path);p.add_argument('--repo-root',type=Path,default=HERE.parents[2]);p.add_argument('--study-source',type=Path,help='Only for relocated source handoff verification; default canonical tasks study')
 p.add_argument('--chromium',type=Path,help='Optional explicitly requested local Chromium executable actual capture');p.add_argument('--capture-dir',type=Path,help='Optional authorized local temp HTML/PNG location accessible to Chromium')
 a=p.parse_args();root=a.repo_root.resolve();role=root/'tasks/willow/studies/semantic-face-patch';study=(a.study_source or role).resolve();protocol=HERE/'portable-fidelity-protocol.json';proto=json.loads(protocol.read_text())
 lineage=json.loads((HERE/'source-lineage.json').read_text())['files']
 for name,v in lineage.items():
  file=protocol if name==protocol.name else study/name
  if sha(file)!=v['current_sha256']:raise RuntimeError(f'Q10 source lineage mismatch: {name}')
 out=(a.evaluate_existing or a.out).resolve() if (a.evaluate_existing or a.out) else None
 if out is None:raise ValueError('Use --out with a fresh directory, or --evaluate-existing')
 env=dict(os.environ,ANIMAKE_WILLOW_STUDY_DIR=str(out),ANIMAKE_Q10_PROTOCOL=str(protocol),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 def call(*args):subprocess.run([str(i)for i in args],cwd=root,env=env,check=True)
 def script(name):call(sys.executable,study/name)
 def verify():
  for name,key in [('continuous-face-features.glb','baselineGlbSha256'),('continuous-fixed-shade-receipt.json','fixedFieldSha256'),('continuous-portable-shade.glb','portableGlbSha256')]:
   if sha(out/name)!=proto[key]:raise RuntimeError(f'Frozen historical Q10 input/output differs: {name}; do not claim historical replay or run the frozen evaluation')
 def evaluate():
  verify()
  script('continuous-portable-shade-report.py');script('continuous-portable-fidelity-report.py')
  print('Actual stock-loader evidence evaluated in',out)
 if a.evaluate_existing:
  if not out.is_dir():raise ValueError('existing output not found')
  if a.chromium or a.out:raise ValueError('evaluate-existing does not refit or recapture')
  evaluate();return
 if out.exists():raise ValueError('Choose a fresh private output folder')
 if out==HERE or HERE in out.parents or out==study or study in out.parents:raise ValueError('Choose output outside checked-in source')
 if a.source_crops:
  call(sys.executable,role/'run.py','--source-crops',a.source_crops.resolve(),'--out',out)
 else:
  inp=a.role_output.resolve();out.mkdir(parents=True)
  required=['continuous-face-features.glb','continuous-face-features-mesh.json','continuous-base-source-observations.json']+[f'source-bare-{f}.jpg'for f in (0,50,80,140,190,210)]+[f'base-source-mask-f{f}.png'for f in (0,50,80,140,190,210)]
  for f in required:shutil.copyfile(inp/f,out/f)
  # The historical source-crop hashes are already in the original role
  # preparation module. Read exact expected table by runpy without execution.
  import runpy
  expected=runpy.run_path(str(role/'prepare-continuous-source.py'))['FRAMES']
  for f,h in expected.items():
   if sha(out/f'source-bare-{f}.jpg')!=h:raise RuntimeError(f'Not exact historical crop {f}')
 if sha(out/'continuous-face-features.glb')!=proto['baselineGlbSha256']:raise RuntimeError('Existing original carrier GLB hash mismatch')
 script('continuous-fixed-shade.py');script('continuous-portable-shade.py');verify()
 js=out/'q10-view.js';call(root/'node_modules/.bin/esbuild',study/'continuous-toon-view.ts','--bundle','--platform=browser','--format=iife',f'--outfile={js}')
 def page(fidelity):
  data=[('cameras',(out/'continuous-base-source-observations.json').read_text()),('old',base64.b64encode((out/'continuous-face-features.glb').read_bytes()).decode()),('portable',base64.b64encode((out/'continuous-portable-shade.glb').read_bytes()).decode()),('shade',(out/'continuous-fixed-shade-receipt.json').read_text())]
  if fidelity:data.append(('fidelity',protocol.read_text()))
  html='<html><head><meta charset="utf-8"><title>Wait</title><style>body{margin:0;overflow:hidden}canvas{display:block}</style></head><body>'+''.join(f'<script id="{name}" type="text/plain">{value}</script>'for name,value in data)+'<script>'+js.read_text()+'</script></body></html>'
  f=out/('continuous-portable-fidelity.html'if fidelity else 'continuous-portable-shade.html');f.write_text(html);return f
 pages=[page(False),page(True)]
 if not a.chromium:
  print('Exact field receipt and portable GLB match frozen hashes. Prepared two actual viewer pages:',[str(x)for x in pages],'. To evaluate actual pixels, capture sizes 1680x1400 and 2240x1050 and name each stem-actual.png; then use --evaluate-existing. No new render is claimed here.')
  return
 capture=(a.capture_dir or out).resolve();capture.mkdir(parents=True,exist_ok=True)
 browser=a.chromium.absolute()
 if not browser.is_file() or not os.access(browser,os.X_OK):raise ValueError('chromium must be an executable local path')
 with tempfile.TemporaryDirectory(prefix='q10-capture-',dir=capture) as t:
  t=Path(t)
  for page1,(width,height)in zip(pages,[(1680,1400),(2240,1050)]):
   html=t/page1.name;shutil.copyfile(page1,html);img=t/(page1.stem+'-actual.png')
   from PIL import Image,ImageStat
   for attempt in range(2):
    profile=t/f'{page1.stem}-browser-profile-{attempt}'
    img.unlink(missing_ok=True)
    call(browser,'--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--enable-webgl',f'--user-data-dir={profile}',f'--window-size={width},{height}','--hide-scrollbars','--virtual-time-budget=18000',f'--screenshot={img}',html.as_uri())
    with Image.open(img) as picture:
     ready=picture.size==(width,height) and max(ImageStat.Stat(picture.convert('RGB')).stddev)>10
    if ready:break
    print(f'WebGL capture not ready for {page1.stem}; repeating the same frozen view once.',file=sys.stderr)
   if not ready:raise RuntimeError(f'WebGL capture failed for {page1.stem}; use the provided page and --evaluate-existing')
   shutil.copyfile(img,out/img.name)
 evaluate()
if __name__=='__main__':main()
