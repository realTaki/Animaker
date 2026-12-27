"""Independent actual WebGL render of exported GLB with 4 named morphs."""
import argparse,base64,os,json
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('glb',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);root=Path(__file__).resolve().parents[2];font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
states=['neutral','blinkHalf','blinkNear','mouthSmall','mouthWide'];angles=[0,40,75]
with sync_playwright() as pw:
 br=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);page=br.new_page(viewport={'width':650,'height':650});page.goto((root/'dist/manju/morph-readback.html').as_uri(),timeout=120000);page.wait_for_function('!!window.morphStudy',timeout=120000)
 receipt=page.evaluate('(b)=>morphStudy.load(b)',base64.b64encode(a.glb.read_bytes()).decode());print(receipt,flush=True)
 for state in states:
  for yaw in angles:
   b=page.evaluate('(v)=>morphStudy.draw(...v)',[state,yaw,600,.72,[0,.37,0]]);(a.out/f'{state}-{yaw}.png').write_bytes(base64.b64decode(b.split(',')[1]))
 for yaw in angles:
  b=page.evaluate('(v)=>morphStudy.draw(...v)',['neutral',yaw,600,.72,[0,.37,0],None,'clay']);(a.out/f'clay-{yaw}.png').write_bytes(base64.b64decode(b.split(',')[1]))
 # Exercise exported animation weights in the real browser, not only direct target assignment.
 for name,time in [('Blink',.23),('Mouth',.34)]:
  b=page.evaluate('(v)=>morphStudy.draw(...v)',[name,40,600,.72,[0,.37,0],time]);(a.out/f'animation-{name}.png').write_bytes(base64.b64decode(b.split(',')[1]))
 (a.out/'readback-receipt.json').write_text(json.dumps(receipt,indent=2));br.close()
W=245;out=Image.new('RGB',((W+7)*len(angles)+12,(W+27)*len(states)+64),'#f6f2ef');d=ImageDraw.Draw(out);d.text((8,8),'Portable GLB / actual loaded morph targets',font=font(19),fill='#302f40');d.text((8,33),'Only standard GLTFLoader; no character generators are present',font=font(12),fill='#625b68')
for j,state in enumerate(states):
 y=56+j*(W+27);d.text((8,y),state,font=font(13),fill='#302f40')
 for i,z in enumerate(angles):
  x=8+i*(W+7);out.paste(Image.open(a.out/f'{state}-{z}.png').resize((W,W),Image.Resampling.LANCZOS),(x,y+18))
out.save(a.out/'portable-actual-morphs.jpg',quality=94)

W=300;out=Image.new('RGB',((W+7)*len(angles)+12,2*(W+30)+60),'#f6f2ef');d=ImageDraw.Draw(out);d.text((8,8),'Actual GLB / neutral clay and final toon appearance',font=font(19),fill='#302f40')
for j,state in enumerate(['clay','neutral']):
 y=43+j*(W+30);d.text((8,y),state,font=font(13),fill='#625b68')
 for i,z in enumerate(angles):out.paste(Image.open(a.out/f'{state}-{z}.png').resize((W,W),Image.Resampling.LANCZOS),(8+i*(W+7),y+17))
out.save(a.out/'portable-clay-vs-toon.jpg',quality=94)
