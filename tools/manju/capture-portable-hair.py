"""Render a silent actual standard GLB turntable; no generator module."""
import argparse,base64,os,json,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('glb',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True);f=a.out/'frames';f.mkdir(exist_ok=True);root=Path(__file__).resolve().parents[2]
with sync_playwright() as w:
 b=w.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':680,'height':680});page.goto((root/'dist/manju/morph-readback.html').as_uri(),timeout=180000);page.wait_for_function('!!window.morphStudy',timeout=180000)
 receipt=page.evaluate('(x)=>morphStudy.load(x)',base64.b64encode(a.glb.read_bytes()).decode());(a.out/'receipt.json').write_text(json.dumps(receipt))
 for i in range(72):
  z=page.evaluate('(v)=>morphStudy.draw(...v)',['neutral',i*5,680,2.5,[0,-.04,0]]);(f/f'{i:03d}.png').write_bytes(base64.b64decode(z.split(',')[1]))
 b.close()
subprocess.run(['ffmpeg','-y','-v','error','-framerate','12','-i',str(f/'%03d.png'),'-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',str(a.out/'portable-turntable.mp4')],check=True)
W=280;out=Image.new('RGB',(4*(W+8)+8,3*(W+29)+56),'#f6f2ef');d=ImageDraw.Draw(out);font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
d.text((8,10),'Portable neutral GLB / standard loader / 12 of 72 actual views',font=font(19),fill='#302f40')
for j in range(12):
 x=8+j%4*(W+8);y=40+j//4*(W+29);d.text((x,y),f'{j*30}°',font=font(13),fill='#625b68');out.paste(Image.open(f/f'{j*6:03d}.png').resize((W,W),Image.Resampling.LANCZOS),(x,y+18))
out.save(a.out/'portable-12-view.jpg',quality=93)
