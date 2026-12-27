"""True connected head-neck and shoulder render with the same calibrated head
pose and original source framing. No chopping source neck or repainting.
"""
import argparse,base64,os,json,subprocess,io
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
root=Path(__file__).resolve().parents[2];f=json.loads(a.fit.read_text())
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'])
 page=browser.new_page(viewport={'width':600,'height':600});page.goto((root/'dist/manju/calibrated.html').as_uri());page.wait_for_function('!!window.cageStudy',timeout=90000)
 pose=f['common_pose_fitted']
 for v in f['cage_fit']+f['cage_holdout']:
  payload=['sculpt-connected',pose['roll_deg'],pose['pitch_deg'],pose['scale'],v['yaw_deg'],*v['offset'],680,1.75,-.235]
  b=page.evaluate('(v)=>cageStudy.draw(...v)',payload);(a.out/('connected-'+str(v['frame'])+'.png')).write_bytes(base64.b64decode(b.split(',')[1]))
 browser.close()
W=300;h=W;font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
for group in ['fit','holdout']:
 views=f['cage_'+group];out=Image.new('RGB',(len(views)*(W+6)+12,2*W+100),'#f6f2ef');d=ImageDraw.Draw(out)
 d.text((10,7),'Connected head and neck  //  '+group+' poses / shared rigid calibration',font=font(19),fill='#302f40')
 for i,v in enumerate(views):
  n=v['frame'];x=6+i*(W+6)
  raw=Image.open(io.BytesIO(subprocess.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-']))).convert('RGB')
  span=1.75*528;step=span/W;cy=388+.235*528
  rt=raw.transform((W,h),Image.Transform.AFFINE,(step,0,360-span/2,0,step,cy-span/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
  out.paste(rt,(x,45));out.paste(Image.open(a.out/f'connected-{n}.png').resize((W,h)),(x,h+74));d.text((x+4,2*h+78),v['name']+' / '+str(n),font=font(13),fill='#302f40')
 d.text((9,30),'OBSERVED SOURCE / raw, same framing',font=font(12),fill='#666277');d.text((9,h+59),'RENDER / continuous neck and head skin surface',font=font(12),fill='#666277')
 out.save(a.out/f'{group}-connected-comparison.jpg',quality=94)
