"""Measure skin vs lock in real deformed camera depth (two renders without occluder)."""
from pathlib import Path
import argparse,base64,os,json
from PIL import Image
import numpy as np
from playwright.sync_api import sync_playwright
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--angles',default='18,23,28,32,40');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 with sync_playwright() as pw:
  b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process']);pg=b.new_page(viewport={'width':480,'height':520});errors=[];pg.on('pageerror',lambda e:errors.append(str(e)));pg.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
  pg.goto(Path('dist/anime-pilot.html').resolve().as_uri()+'?plate=1');pg.wait_for_function('!!window.pilotStudy',timeout=180000);report={}
  for ang in map(int,a.angles.split(',')):
   images=[]
   for label,skin,showHair,probe,hairIDs in [('skinZ',1,0,3,0),('hairZ',0,1,0,2),('hairID',0,1,0,1),('colour',1,1,0,0)]:
    pg.evaluate('([s,g,p,h])=>{pilotStudy.skinVisible(s);pilotStudy.hairIDs(h);pilotStudy.probe(g,p,true,true);}',[skin,showHair,probe,hairIDs]);data=pg.evaluate('a=>pilotStudy.capture(a,"refined","ink",false,true)',ang);file=a.out/f'{label}-{ang}.png';file.write_bytes(base64.b64decode(data.split(',')[1]));images.append(np.array(Image.open(file)).astype(int))
   skin,hair,ids,rgb=images;Y,X=np.indices(skin.shape[:2]); valid=(ids[:,:,0]==64)&(skin[:,:,2]<2)&(hair[:,:,2]<2)&(X>235)&(Y>150)&(Y<290)&(rgb[:,:,0]>175)&(rgb[:,:,0]>rgb[:,:,2]+28)
   if valid.any():
    dx=(hair[:,:,0]-skin[:,:,0])*256+hair[:,:,1]-skin[:,:,1];dx=((dx+32768)%65536-32768)*1000/65535.;vals=dx[valid];mask=np.where(valid & (dx>0),dx,0);y,x=np.unravel_index(np.argmax(mask),mask.shape)
    report[ang]={'warmPixelsOverLock':int(valid.sum()),'inFrontPixels':int((vals>0).sum()),'medianPenetrationMm':round(float(np.median(vals)),2),'maxPenetrationMm':round(float(mask[y,x]),2),'at':[int(x),int(y)]}
   else:report[ang]={'warmPixelsOverLock':0}
   print(ang,report[ang],flush=True)
  assert not errors,errors;(a.out/'measurements.json').write_text(json.dumps(report,indent=2));b.close()
if __name__=='__main__':main()
