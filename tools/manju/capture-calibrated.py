"""Private observed pose render. Keep raw source framing; shared tilt/scale
and the estimated camera yaw/translations are read from the numerical fit.
"""
import argparse,base64,os,json,subprocess,io
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
root=Path(__file__).resolve().parents[2];f=json.loads(a.fit.read_text())
# 8 matched views; sources have the original tilt throughout, not de-rolled.
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'])
 page=browser.new_page(viewport={'width':600,'height':600});page.goto((root/'dist/manju/calibrated.html').as_uri());page.wait_for_function('!!window.cageStudy',timeout=90000)
 for m,shape in [('seed','seed'),('cage','sculpt')]:
  pose=f['common_pose_seed' if m=='seed' else 'common_pose_fitted']
  for v in f[m+'_fit']+f[m+'_holdout']:
   payload=[shape,pose['roll_deg'],pose['pitch_deg'],pose['scale'],v['yaw_deg'],*v['offset'],560]
   b=page.evaluate('(v)=>cageStudy.draw(...v)',payload);(a.out/(m+'-'+str(v['frame'])+'.png')).write_bytes(base64.b64decode(b.split(',')[1]))
  for yaw in [0,40,75,90,180,270,320]:
   b=page.evaluate('(v)=>cageStudy.draw(...v)',[shape,0,0,1,yaw,0,0,560]);(a.out/(m+'-neutral-'+str(yaw)+'.png')).write_bytes(base64.b64decode(b.split(',')[1]))
 browser.close()
W=280;h=280;font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
for group in ['fit','holdout']:
 views=f['cage_'+group];out=Image.new('RGB',(len(views)*(W+6)+12,3*W+116),'#f6f2ef');d=ImageDraw.Draw(out)
 d.text((10,7),'One symmetric head + one shared rigid tilt // '+group+' views',font=font(19),fill='#302f40')
 for i,v in enumerate(views):
  n=v['frame'];x=6+i*(W+6)
  raw=Image.open(io.BytesIO(subprocess.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-']))).convert('RGB')
  span=1.30*528;step=span/W
  rt=raw.transform((W,h),Image.Transform.AFFINE,(step,0,360-span/2,0,step,388-span/2),Image.Resampling.BICUBIC)
  for k,im in enumerate([rt,Image.open(a.out/f'seed-{n}.png').resize((W,h)),Image.open(a.out/f'cage-{n}.png').resize((W,h))]):
   out.paste(im,(x,43+k*(h+25)))
  d.text((x+4,3*h+98),v['name']+' / '+str(n),font=font(13),fill='#302f40')
 for yy,l in [(30,'OBSERVED SOURCE / raw'),(h+56,'SEED / calibrated rigid pose'),(2*h+81,'SCULPT / one fitted cage and same pose model')]: d.text((9,yy),l,font=font(12),fill='#666277')
 out.save(a.out/f'{group}-calibrated-comparison.jpg',quality=94)
