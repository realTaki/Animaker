"""Opaque actual topology (no x-ray), and index-preserving relaxation highlights."""
import argparse,base64,os,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
import numpy as np
p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);root=Path(__file__).resolve().parents[2]
font=lambda sz:ImageFont.truetype('DejaVuSans.ttf',sz)
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'])
 page=browser.new_page(viewport={'width':740,'height':740});page.goto((root/'dist/manju/topology.html').as_uri());page.wait_for_function('!!window.topologyStudy',timeout=90000)
 def snap(name,args):
  d=page.evaluate('(v)=>topologyStudy.draw(...v)',args);(a.out/f'{name}.png').write_bytes(base64.b64decode(d['png'].split(',')[1]));return d['stats']
 for level in range(3):
  for yaw in [0,60,180]: print(level,yaw,snap(f'level{level}-{yaw}',[level,False,yaw,680,1.42,[0,.38,0],False,True]),flush=True)
 report=page.evaluate('topologyStudy.badReport()')
 # Select genuinely changed triangle cluster in a visible near-side region.
 C=report['changed'];print('recovered',len(C),flush=True)
 for v in C:print(v)
 # Choose the densest spatial cluster of recovered triangles. The camera
 # looks toward its exterior side (with estimated surface normal direction).
 q=np.asarray([v['center'] for v in C]);dist=np.linalg.norm(q[:,None]-q[None,:],axis=2);j=int(np.argmax((dist<.14).sum(axis=1)));g=q[j];sel=q[dist[j]<.14];target=sel.mean(0)
 yaw=float(np.degrees(np.arctan2(target[0],target[2])));pitch=float(np.clip(np.degrees(np.arctan2(target[1]-.43,np.hypot(target[0],target[2]))),-60,40))
 print('detail target',target.tolist(),yaw,pitch,flush=True)
 for b in [False,True]:
  snap(f'bad-full-{int(b)}',[2,b,yaw,740,1.42,[0,.38,0],True,True,pitch])
  snap(f'bad-local-{int(b)}',[2,b,yaw,740,.29,target.tolist(),True,True,pitch])
 (a.out/'triangle-report.json').write_text(json.dumps(dict(report,detail_camera={'yaw':yaw,'pitch':pitch,'target':target.tolist()}),indent=2));browser.close()
W=340;dout=Image.new('RGB',(3*(W+8)+12,3*(W+28)+72),'#f6f2ef');d=ImageDraw.Draw(dout);d.text((8,7),'Actual opaque mesh / visible topology only',font=font(20),fill='#302f40');d.text((8,33),'Same character cage; no eye or line-art overlays, no hidden back edges',font=font(14),fill='#575361')
for level,title in enumerate(['L0  ·  433 vertices / 408 quads + 24 crown triangles','L1  ·  1,729 vertices / 1,704 quads','L2 · 6,865 vertices / 13,632 triangles']):
 y=65+level*(W+28);d.text((8,y),title,font=font(14),fill='#302f40')
 for i,yaw in enumerate([0,60,180]):dout.paste(Image.open(a.out/f'level{level}-{yaw}.png').resize((W,W),Image.Resampling.LANCZOS),(8+i*(W+8),y+23))
dout.save(a.out/'opaque-levels.jpg',quality=95)
W=430;out=Image.new('RGB',(2*(W+8)+12,2*(W+28)+91),'#f6f2ef');d=ImageDraw.Draw(out);d.text((8,7),'Same triangle indices / local surface-constrained relaxation',font=font(19),fill='#302f40');d.text((8,33),'Red: <10°  •  green: same triangle recovered to ≥10°  •  violet: new <10°',font=font(13),fill='#575361')
for j,b in enumerate([0,1]):
 y=62+j*(W+28);d.text((8,y),['BEFORE','AFTER / topology unchanged'][j],font=font(14),fill='#302f40')
 for i,kind in enumerate(['full','local']):out.paste(Image.open(a.out/f'bad-{kind}-{b}.png').resize((W,W),Image.Resampling.LANCZOS),(8+i*(W+8),y+22))
out.save(a.out/'opaque-relax-local.jpg',quality=95)
