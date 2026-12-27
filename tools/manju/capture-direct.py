"""Same raw frames and fixed calibration, true explicitly sculpted asset.
Overlay only actually visible lower skin silhouette; no warping or relighting.
"""
import argparse,base64,os,json,subprocess,io
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import numpy as np
from scipy import ndimage
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
root=Path(__file__).resolve().parents[2];f=json.loads(a.fit.read_text());pose=f['common_pose_fitted'];rows=[]
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'])
 page=browser.new_page(viewport={'width':680,'height':680});page.goto((root/'dist/manju/calibrated.html').as_uri());page.wait_for_function('!!window.cageStudy',timeout=90000)
 for kind in ['direct-seed','direct-sculpt']:
  for v in f['cage_fit']+f['cage_holdout']:
   payload=[kind,pose['roll_deg'],pose['pitch_deg'],pose['scale'],v['yaw_deg'],*v['offset'],680,1.75,-.235]
   b=page.evaluate('(v)=>cageStudy.draw(...v)',payload);(a.out/(kind+'-'+str(v['frame'])+'.png')).write_bytes(base64.b64decode(b.split(',')[1]))
 browser.close()
W=300;h=W;font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s);span=1.75*528;cy=388+.235*528
def skin(im):a=np.asarray(im).astype(int);r,g,b=a.transpose(2,0,1);return (r-g>12)&(r-b>19)&(r>150)
def sides(mask,y):
 vals=[]
 for yy in range(y-1,y+2):
  if 0<=yy<mask.shape[0]:
   xx=np.flatnonzero(ndimage.binary_closing(mask[yy],structure=np.ones(5)))
   if len(xx)>10:vals.append([xx.min(),xx.max()])
 return np.median(vals,axis=0) if vals else None
for group in ['fit','holdout']:
 views=f['cage_'+group];out=Image.new('RGB',(len(views)*(W+6)+12,3*W+116),'#f6f2ef');d=ImageDraw.Draw(out)
 d.text((10,7),'Direct low-mesh sculpture / '+group+' poses, same physical camera',font=font(19),fill='#302f40')
 overlay=Image.new('RGB',(len(views)*(W+6)+12,W+80),'#f6f2ef');od=ImageDraw.Draw(overlay);od.text((10,8),'Lower skin contour / source magenta, prior low mesh orange, sculpt cyan',font=font(18),fill='#302f40')
 for i,v in enumerate(views):
  n=v['frame'];x=6+i*(W+6)
  raw=Image.open(io.BytesIO(subprocess.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-']))).convert('RGB')
  step=span/W;rt=raw.transform((W,h),Image.Transform.AFFINE,(step,0,360-span/2,0,step,cy-span/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
  ims=[rt,*[Image.open(a.out/f'{k}-{n}.png').convert('RGB').resize((W,h),Image.Resampling.LANCZOS) for k in ['direct-seed','direct-sculpt']]]
  for j,im in enumerate(ims):out.paste(im,(x,42+j*(h+25)))
  d.text((x+4,3*h+96),v['name']+' / '+str(n),font=font(13),fill='#302f40')
  ghost=Image.blend(rt,Image.new('RGB',rt.size,'white'),.50);gd=ImageDraw.Draw(ghost);masks=[skin(im) for im in ims]
  st=590 if n==0 else 568 if n in [42,30,48,138] else 548;err=[[],[]]
  for k,col in enumerate(['#c72c83','#c88436','#008caa']):
   last=None
   for py in range(st,663,3):
    yy=round((py-(cy-span/2))/step);b=sides(masks[k],yy);ref=sides(masks[0],yy)
    if b is None:last=None;continue
    if k and ref is not None:err[k-1].extend(abs(b-ref)*step/528)
    if last is not None:
     for j in range(2):gd.line((last[1][j],last[0],b[j],yy),fill=col,width=2)
    last=(yy,b)
  overlay.paste(ghost,(x,40));od.text((x+5,W+44),v['name'],font=font(13),fill='#393649')
  rows.append(dict(frame=n,old=float(np.mean(err[0])),new=float(np.mean(err[1])),samples=len(err[0]),group=group))
 for yy,cap in [(28,'RAW SOURCE'),(W+53,'ACTUAL INITIAL LOW-POLY / two subdivisions'),(2*W+78,'ACTUAL DIRECT SCULPT / same topology and two subdivisions')]: d.text((9,yy),cap,font=font(12),fill='#666277')
 out.save(a.out/(group+'-direct-comparison.jpg'),quality=94);overlay.save(a.out/(group+'-lower-contour-overlay.jpg'),quality=94)
(a.out/'pixel-lower-edges.json').write_text(json.dumps(rows,indent=2))
