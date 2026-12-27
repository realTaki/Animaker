"""Actual mesh slide-relax render check: same pose/camera before and after,
with wireframe and visible silhouette envelopes from independent PNGs."""
import argparse,base64,os,json
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import numpy as np
from scipy import ndimage
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
root=Path(__file__).resolve().parents[2];f=json.loads(a.fit.read_text());pose=f['common_pose_fitted'];views=f['cage_fit']+f['cage_holdout']
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'])
 page=browser.new_page(viewport={'width':600,'height':600});page.goto((root/'dist/manju/calibrated.html').as_uri());page.wait_for_function('!!window.cageStudy',timeout=90000)
 for kind in ['direct-sculpt','direct-relaxed']:
  for v in views:
   payload=[kind,pose['roll_deg'],pose['pitch_deg'],pose['scale'],v['yaw_deg'],*v['offset'],560,1.55,-.18]
   b=page.evaluate('(v)=>cageStudy.draw(...v)',payload);(a.out/(kind+'-'+str(v['frame'])+'.png')).write_bytes(base64.b64decode(b.split(',')[1]))
  for yaw in [0,85,180]:
   b=page.evaluate('(v)=>cageStudy.draw(...v)',[kind,pose['roll_deg'],pose['pitch_deg'],pose['scale'],yaw,0,0,560,1.40,-.08,True]);(a.out/(kind+'-wire-'+str(yaw)+'.png')).write_bytes(base64.b64decode(b.split(',')[1]))
 browser.close()
W=245;font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
def skin(im):
 a=np.asarray(im).astype(int);r,g,b=a.transpose(2,0,1);return (r-g>10)&(r-b>17)&(r>145)
def row(m,y):
 q=np.flatnonzero(ndimage.binary_closing(m[y],structure=np.ones(5)));return (q.min(),q.max()) if len(q)>12 else None
metrics=[]
for group,subset in [('fit',views[:5]),('holdout',views[5:])]:
 out=Image.new('RGB',(len(subset)*(W+6)+14,W*3+112),'#f6f2ef');d=ImageDraw.Draw(out);d.text((10,7),'Same explicit mesh after constrained tangent relaxation / '+group,font=font(17),fill='#28283a')
 for i,v in enumerate(subset):
  x=7+i*(W+6);y=43;n=v['frame'];ims=[Image.open(a.out/f'{k}-{n}.png').convert('RGB').resize((W,W)) for k in ['direct-sculpt','direct-relaxed']]
  orig=[skin(Image.open(a.out/f'{k}-{n}.png').convert('RGB')) for k in ['direct-sculpt','direct-relaxed']]
  out.paste(ims[0],(x,y));out.paste(ims[1],(x,y+W+25))
  ghost=Image.blend(ims[0],Image.new('RGB',(W,W),'white'),.50);gd=ImageDraw.Draw(ghost);masks=[skin(im) for im in ims];delta=[]
  for k,col in [(0,'#d28b30'),(1,'#008ba0')]:
   last=None
   for yy in range(12,W-20):
    b=row(masks[k],yy)
    if b is None:last=None;continue
    if last is not None:
     for j in [0,1]:gd.line((last[j],yy-1,b[j],yy),fill=col,width=2)
    last=b
  for yy in range(20,orig[0].shape[0]-40):
   p0=row(orig[0],yy);p1=row(orig[1],yy)
   if p0 and p1:delta.extend(abs(np.array(p0)-np.array(p1))*1.55/560)
  metrics.append({'frame':n,'mean_edge_delta_H':float(np.mean(delta)),'max_edge_delta_H':float(np.max(delta))})
  out.paste(ghost,(x,y+2*(W+25)));d.text((x+4,3*W+98),v['name'],font=font(12),fill='#393649')
 for yy,l in [(30,'ORIGINAL SCULPT'),(W+54,'RELAXED / same topology'),(2*W+79,'OUTLINES / original orange, relaxed cyan')]:d.text((10,yy),l,font=font(12),fill='#666277')
 out.save(a.out/(group+'-relax-comparison.jpg'),quality=93)
out=Image.new('RGB',(3*(W+6)+14,2*W+92),'#f6f2ef');d=ImageDraw.Draw(out);d.text((10,8),'Actual topology, same indices before and after relaxation',font=font(18),fill='#28283a')
for i,yaw in enumerate([0,85,180]):
 x=7+i*(W+6)
 for j,kind in enumerate(['direct-sculpt','direct-relaxed']):out.paste(Image.open(a.out/f'{kind}-wire-{yaw}.png').resize((W,W)),(x,40+j*(W+24)))
 d.text((x+4,2*W+69),str(yaw)+' degrees',font=font(13),fill='#393649')
d.text((10,W+45),'RELAXED',font=font(12),fill='#666277');out.save(a.out/'wire-before-after.jpg',quality=93)
(a.out/'pixel-outline-delta.json').write_text(json.dumps(metrics,indent=2))
