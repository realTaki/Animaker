"""Capture actual Three.js WebGL, without postprocessed character features."""
import argparse,base64,os
from pathlib import Path
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--html',type=Path,default=None);p.add_argument('--angles',default='0,30,45,52,56,60,75,90');p.add_argument('--bust',action='store_true');p.add_argument('--perspective',action='store_true');p.add_argument('--bare',action='store_true');p.add_argument('--normals',action='store_true');p.add_argument('--id',action='store_true');p.add_argument('--groom-id',action='store_true');p.add_argument('--leaf-id',action='store_true');p.add_argument('--auricle-id',action='store_true');p.add_argument('--uncover',action='store_true');p.add_argument('--head',action='store_true');p.add_argument('--pitch',type=float,default=0);p.add_argument('--basis',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2]; a.output.mkdir(parents=True,exist_ok=True)
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process'])
 pg=b.new_page(viewport={'width':480,'height':520},device_scale_factor=1);errors=[];pg.on('pageerror',lambda e:errors.append(str(e)));pg.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
 pg.goto((a.html or (root/'dist/anime-pilot.html')).resolve().as_uri()+('?perspective=1' if a.perspective else '?plate=1')+('&basis=1' if a.basis else '')+('&bust=1' if a.bust else ''),timeout=180000);pg.wait_for_function('!!window.pilotStudy',timeout=180000)
 print(pg.evaluate('window.pilotStudy.stats'),flush=True)
 if a.auricle_id or a.uncover:pg.evaluate('([show,mode])=>window.pilotStudy.probe(show,mode,true,true)',[not a.uncover,4 if a.auricle_id else 0])
 if a.bare or a.normals:pg.evaluate('()=>window.pilotStudy.bareHead(true)')
 if a.normals:pg.evaluate('()=>window.pilotStudy.probe(false,1,false,true)')
 if a.groom_id:pg.evaluate('window.pilotStudy.hairIDs(true)')
 if a.leaf_id:pg.evaluate('window.pilotStudy.hairIDs(3)')
 if a.id:pg.evaluate('window.pilotStudy.semantic(true)')
 for textangle in a.angles.split(','):
  ang=float(textangle)
  if a.head:pg.evaluate('a=>window.pilotStudy.headYaw(-a)',ang)
  uri=pg.evaluate('([a,e])=>window.pilotStudy.capture(a,"refined","ink",false,true,e)',[0 if a.head else ang,a.pitch]);(a.output/f'{textangle}.png').write_bytes(base64.b64decode(uri.split(',')[1]))
 assert not errors,errors
