"""Same-camera controls using the very same two skin vertex shaders. Surface
pass is lit by post-deformation triangle normals, not authored toon normals."""
import argparse,base64,os
from pathlib import Path
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright
from report import font
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--angles',default='0,23,40,50,64,90');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 angles=list(map(int,a.angles.split(',')))
 passes=[('R9',1,0,1,0,0),('corrected',1,0,1,1,0),('no hair',0,0,1,1,0),('no fringe shade',0,0,0,1,0),('R9 geometry',0,1,0,0,0),('new geometry',0,1,0,1,0),('visible ID',1,0,1,1,1),('exposed ID',0,0,1,1,1)]
 with sync_playwright() as pw:
  b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process'])
  pg=b.new_page(viewport={'width':480,'height':520},device_scale_factor=1);err=[];pg.on('pageerror',lambda e:err.append(str(e)));pg.on('console',lambda m:err.append(m.text) if m.type=='error' else None)
  pg.goto((Path('dist/anime-pilot.html').resolve()).as_uri()+'?plate=1');pg.wait_for_function('!!window.pilotStudy',timeout=180000)
  plate=Image.new('RGB',(108+178*len(angles),22+101*len(passes)),'#ededed');draw=ImageDraw.Draw(plate)
  for i,ang in enumerate(angles):draw.text((115+178*i,1),f'camera {ang}°',font=font(12),fill='#242b35')
  for j,(name,*spec) in enumerate(passes):
   pg.evaluate('v=>{pilotStudy.probe(...v.slice(0,4));pilotStudy.semantic(v[4]);}',list(map(bool,spec)));draw.text((1,52+j*101),name,font=font(13),fill='#242b35')
   for i,ang in enumerate(angles):
    uri=pg.evaluate('a=>pilotStudy.capture(a,"refined","ink",false,true)',ang);out=a.out/f'{j}-{ang}.png';out.write_bytes(base64.b64decode(uri.split(',')[1]))
    im=Image.open(out); # same raw fixed crop, no centering or nonuniform image stretch
    im=im.crop((55,182,411,384)).resize((178,101),Image.Resampling.LANCZOS);plate.paste(im,(108+178*i,22+101*j))
  assert not err,err;plate.save(a.out/'brow-ab.jpg',quality=94);b.close()
if __name__=='__main__':main()
