"""Independent signed/pitched/rolling-camera evidence. Produces a contact sheet,
per-degree pupil travel, and same-lens old/new raw views without registration."""
from pathlib import Path
import argparse,base64,os,json
from PIL import Image,ImageDraw
from playwright.sync_api import sync_playwright
from masks import eyes
from report import font
def save(pg,spec,out):
 yaw,pitch,head,ids=spec;pg.evaluate('([h,i])=>{pilotStudy.headYaw(h);pilotStudy.semantic(i)}',[head,ids])
 data=pg.evaluate('([y,p])=>pilotStudy.capture(y,"refined","ink",false,true,p)',[yaw,pitch]);out.write_bytes(base64.b64decode(data.split(',')[1]))
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--html',type=Path,default=Path('dist/anime-pilot.html'));p.add_argument('--study',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 with sync_playwright() as pw:
  b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process']);pg=b.new_page(viewport={'width':480,'height':520},device_scale_factor=1);err=[];pg.on('pageerror',lambda e:err.append(str(e)));pg.on('console',lambda m:err.append(m.text) if m.type=='error' else None);pg.goto(a.html.resolve().as_uri()+('?plate=1' if a.study else ''));pg.wait_for_function('!!window.pilotStudy',timeout=180000)
  scenes=[(-45,12,0),(-45,0,0),(-45,-12,0),(0,0,0),(45,12,0),(45,0,0),(45,-12,0),(75,0,0),(0,0,45),(0,0,-45),(0,15,50),(0,-15,-50),(-90,0,0),(90,0,0),(115,0,0),(150,0,0)]
  sheet=Image.new('RGB',(4*216,4*257),'#f0f1f4');d=ImageDraw.Draw(sheet)
  for j,(y,p,h) in enumerate(scenes):
   f=a.out/f'view-{y}-{p}-{h}.png';save(pg,(y,p,h,False),f);im=Image.open(f);im.thumbnail((216,225));x=(j%4)*216;yy=(j//4)*257;sheet.paste(im,(x,yy+25));d.text((x+4,yy+3),f'camera {y:+}°, pitch {p:+}°, head {h:+}°',font=font(12),fill='#28323d')
  sheet.save(a.out/'signed-poses.jpg',quality=94)
  stream={}
  for angle in [-1,0,1,45,50,*range(52,66),75,82,90]:
   f=a.out/f'eye-{angle}.png';save(pg,(angle,0,0,True),f);stream[angle]=eyes(Image.open(f),-1 if angle<0 else 1)
  (a.out/'trajectory.json').write_text(json.dumps(stream,indent=1));assert not err,err;b.close()
if __name__=='__main__':main()
