"""Render matched dressed/bare physical ocular ablations. Keep the same lamp,
lens and camera sweep in all three modes; no post-render redrawing or masks."""
import argparse,base64,os
from pathlib import Path
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('html',type=Path);p.add_argument('output',type=Path);p.add_argument('--cage',action='store_true');p.add_argument('--angles',default='0,40,64,90,105,120,145,180,-45,-90');p.add_argument('--modes',default='2,1,0');p.add_argument('--grooms',default='bare,dressed');p.add_argument('--parts',action='store_true');p.add_argument('--ear-chart',action='store_true',help='Render depth-tested intrinsic cartilage coordinates on the editable Pilot head (use --cage).');p.add_argument('--hair-ids',action='store_true');p.add_argument('--head',action='store_true');p.add_argument('--pitch',type=float,default=0);p.add_argument('--roll',type=float,default=0);p.add_argument('--blink',type=float,default=None);p.add_argument('--lip',type=float,default=0);p.add_argument('--detach-globes',action='store_true');a=p.parse_args()
if a.ear_chart and (not a.cage or a.parts or a.hair_ids):p.error('--ear-chart requires --cage and cannot combine with other ID passes')
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process'])
 pg=b.new_page(viewport={'width':480,'height':520},device_scale_factor=1);errs=[];pg.on('pageerror',lambda e:errs.append(str(e)));pg.on('console',lambda m:errs.append(m.text) if m.type=='error' else None)
 pg.goto(a.html.resolve().as_uri()+'?plate=1'+('&cage=1' if a.cage else ''),timeout=180000);pg.wait_for_function('!!window.pilotStudy',timeout=180000);print(pg.evaluate('window.pilotStudy.stats'),flush=True)
 if a.blink is not None:pg.evaluate('v=>window.pilotStudy.blinkAmount(v)',a.blink)
 if a.hair_ids:pg.evaluate('window.pilotStudy.hairIDs(3)')
 if a.parts:pg.evaluate('window.pilotStudy.semantic(true)')
 for mode in a.modes.split(','):
  pg.evaluate('v=>window.pilotStudy.geometryMode(Number(v))',mode)
  if a.lip:pg.evaluate('v=>window.pilotStudy.lipPart(v)',a.lip)
  if a.detach_globes:pg.evaluate('window.pilotStudy.detachGlobes(true)')
  for groom in a.grooms.split(','):
   pg.evaluate('v=>window.pilotStudy.bareHead(v)',groom=='bare');d=a.output/(('directed','fixed-ink','fixed-3d')[int(mode)]+'-'+groom);d.mkdir(parents=True,exist_ok=True)
   for t in a.angles.split(','):
    if a.head:pg.evaluate('v=>window.pilotStudy.headYaw(-v)',float(t))
    if a.ear_chart:pg.evaluate('window.pilotStudy.probe(true,5,true,true)')
    uri=pg.evaluate('([v,p,r])=>window.pilotStudy.capture(v,"refined","ink",false,true,p,r)',[0 if a.head else float(t),a.pitch,a.roll]);(d/(t+'.png')).write_bytes(base64.b64decode(uri.split(',')[1]))
    if errs:raise Exception(errs)
 b.close()
