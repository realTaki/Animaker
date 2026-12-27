"""Real role geometry screenshots, with and without the eye assembly."""
import argparse,base64,json,os
from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);root=Path(__file__).resolve().parents[2];font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
with sync_playwright() as pw:
 br=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);page=br.new_page(viewport={'width':650,'height':650});page.goto((root/'dist/manju/semantic.html').as_uri());page.wait_for_function('!!window.orbitalStudy',timeout=120000)
 def draw(k,yaw,detail=False,without=False):
  args=[k,yaw,600,.72 if detail else 1.35,[0,.37,0] if detail else [0,.40,0],without]
  b=page.evaluate('(v)=>orbitalStudy.draw(...v)',args);(a.out/f'{k}-{yaw}-{int(detail)}-{int(without)}.png').write_bytes(base64.b64decode(b.split(',')[1]))
 for k in ['old','orb','low','high']:
  for y in [0,40,75,110,180]:
   draw(k,y,detail=k in ['low','high'])
 for y in [0,40,75]:draw('orb',y,detail=True,without=True);draw('orb',y,detail=True);draw('old',y,detail=True)
 for k in ['blink','mouth-open']:
  for y in [0,40,75]:draw(k,y,detail=True)
 report=page.evaluate('orbitalStudy.report()');(a.out/'topology.json').write_text(json.dumps(report,indent=2));br.close()
def sheet(name,rows,angles,detail=False):
 W=255;out=Image.new('RGB',((W+6)*len(angles)+12,(W+33)*len(rows)+63),'#f6f2ef');d=ImageDraw.Draw(out);d.text((8,8),name,font=font(18),fill='#302f40')
 for j,(k,dh,without,title) in enumerate(rows):
  y=39+j*(W+33);d.text((8,y),title,font=font(12),fill='#575361')
  for i,z in enumerate(angles):
   x=8+i*(W+6);out.paste(Image.open(a.out/f'{k}-{z}-{int(dh)}-{int(without)}.png').resize((W,W),Image.Resampling.LANCZOS),(x,y+17))
 for i,y in enumerate(angles):d.text((8+i*(W+6),(W+33)*len(rows)+42),str(y)+'°',font=font(13),fill='#302f40')
 out.save(a.out/(name.replace(' ','-').lower()+'.jpg'),quality=94)
sheet('Actual semantic face mesh',[('old',False,False,'Prior fixed skin'),('orb',False,False,'Physical eyelid, lip and ear geometry')],[0,40,75,110,180])
sheet('Semantic edge flow and real openings',[('low',True,False,'L1 quad ring topology'),('high',True,False,'L2 subdivided quad ring topology'),('orb',True,True,'Actual head, eye and oral cavity removed')],[0,40,75])
sheet('Actual semantic face close up',[('old',True,False,'Original'),('orb',True,False,'Physical aperture')],[0,40,75])

sheet('True fixed surface pose controls',[('orb',True,False,'Neutral'),('blink',True,False,'Eye opening .28'),('mouth-open',True,False,'Mouth opening 2.0')],[0,40,75])
