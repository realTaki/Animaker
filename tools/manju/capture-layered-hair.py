"""Actual layered hair stages and separate raw-video qualitative views.
Hair clip camera poses are approximate, never treated as shared calibrated
bare-head turn data.
"""
import argparse,base64,json,os,subprocess,io
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('out',type=Path);p.add_argument('--turntable',action='store_true');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);root=Path(__file__).resolve().parents[2];font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
angles=[0,45,85,180];states=['old','outer','wire-scalp','wire-inner','wire-outer','wire-lining']
with sync_playwright() as pw:
 br=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);page=br.new_page(viewport={'width':680,'height':680});page.goto((root/'dist/manju/layered-hair.html').as_uri(),timeout=180000,wait_until='domcontentloaded');page.wait_for_function('!!window.hairLayers',timeout=180000)
 for k in states:
  for yaw in angles:
   b=page.evaluate('(v)=>hairLayers.draw(...v)',[k,yaw,680,2.5,-.04]);(a.out/f'{k}-{yaw}.png').write_bytes(base64.b64decode(b.split(',')[1]))
  print(k,'rendered',flush=True)
 (a.out/'mesh-stats.json').write_text(json.dumps(page.evaluate('hairLayers.stats'),indent=2))
 if a.turntable:
  dest=a.out/'turntable';dest.mkdir(exist_ok=True)
  for i in range(72):
   b=page.evaluate('(v)=>hairLayers.draw(...v)',['outer',5*i,680,2.5,-.04]);(dest/f'{i:03d}.png').write_bytes(base64.b64decode(b.split(',')[1]))
  print('actual 72-view turntable rendered',flush=True)
 br.close()
if a.turntable:
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','12','-i',str(a.out/'turntable/%03d.png'),'-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',str(a.out/'turntable.mp4')],check=True)

# Multi-angle contact sheet, exact model-to-model cameras. Source raw
# views cropped to common nominal head height, no per-view shape warps.
W=275
def raw(n):
 b=subprocess.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-'])
 im=Image.open(io.BytesIO(b)).convert('RGB');span=2.5*194;cy=296+.04*194;step=span/W
 return im.transform((W,W),Image.Transform.AFFINE,(step,0,359-span/2,0,step,cy-span/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
ns=[0,49,76,138];out=Image.new('RGB',((W+7)*4+12,3*(W+27)+94),'#f6f2ef');d=ImageDraw.Draw(out);d.text((8,8),'Separate hair clip / actual previous vs independent layered ribbons',font=font(19),fill='#302f40');d.text((8,33),'Source angles & scale approximate; model cameras are identical old/new',font=font(13),fill='#625b68')
for i,(n,yaw) in enumerate(zip(ns,angles)):
 x=8+i*(W+7)
 for j,im in enumerate([raw(n),Image.open(a.out/f'old-{yaw}.png').resize((W,W),Image.Resampling.LANCZOS),Image.open(a.out/f'outer-{yaw}.png').resize((W,W),Image.Resampling.LANCZOS)]):out.paste(im,(x,74+j*(W+27)))
 d.text((x+2,3*(W+27)+68),f'{n/24:.2f}s / ~{yaw}°',font=font(13),fill='#302f40')
for j,l in enumerate(['RAW HAIR SOURCE','PREVIOUS MANTLE / same face','CLOSED LAYERED RIBBONS / same face']):d.text((8,57+j*(W+27)),l,font=font(12),fill='#625b68')
out.save(a.out/'hair-model-source-comparison.jpg',quality=94)
W=260;out=Image.new('RGB',((W+7)*4+12,4*(W+26)+75),'#f6f2ef');d=ImageDraw.Draw(out);d.text((8,8),'Actual hair layer topology / scalp → lining → inner → outer',font=font(18),fill='#302f40')
for j,k in enumerate(['wire-scalp','wire-lining','wire-inner','wire-outer']):
 y=43+j*(W+26);d.text((8,y),k.upper(),font=font(13),fill='#625b68')
 for i,z in enumerate(angles):out.paste(Image.open(a.out/f'{k}-{z}.png').resize((W,W),Image.Resampling.LANCZOS),(8+i*(W+7),y+16))
out.save(a.out/'actual-hair-layer-topology.jpg',quality=94)
