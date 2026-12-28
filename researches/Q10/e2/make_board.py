from pathlib import Path
import argparse,json,hashlib
from PIL import Image,ImageDraw,ImageFont
from experiment import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 for k in ['willow_board','manju_board','run','out']:ap.add_argument('--'+k,type=Path,required=True)
 a=ap.parse_args();d=json.loads((a.run/'results.json').read_text())
 W,H=1660,1300;im=Image.new('RGB',(W,H),'#f7f8fb');dr=ImageDraw.Draw(im)
 def f(n,b=False):
  s='/usr/share/fonts/truetype/liberation/LiberationSans'+('-Bold' if b else '-Regular')+'.ttf'
  try:return ImageFont.truetype(s,n)
  except:return ImageFont.load_default(size=n)
 title=f(40,True);head=f(25,True);body=f(18);small=f(16)
 def t(x,y,s,ft=body,c='#182e44'):dr.text((x,y),s,font=ft,fill=c)
 t(20,10,'Q10/e2 — Soft lighting normals on two actual bare heads',title)
 t(20,60,'Identical physical mesh • 8 cameras × 72 lights × 4 arms • default rejected 7/8 gates',head)
 t(280,102,'Willow · current physical WIP',head);t(930,102,'Manju · M5 physical WIP',head)
 # Crops of exact prior source and ordinary model context (front, nominal views;
 # not measured camera-matched to diagnostic). Both assets are original role models.
 context=[]
 for role,path,boxes,x0 in [
  ('Willow',a.willow_board,[(0,42,280,380),(0,410,280,760)],280),
  ('Manju',a.manju_board,[(0,14,220,270),(0,552,220,810)],930)]:
  board=Image.open(path)
  for i,box in enumerate(boxes):
   tile=board.crop(box);tile.thumbnail((205,190));im.paste(tile,(x0+i*232,134))
   t(x0+i*232,327,['Reference design (nominal)','Actual stock prior'][i],small)
  context.append({'role':role,'sha':sha(path),'crops':boxes})
 t(20,370,'Two-tone diagnostic (normal-only GLB reload); same actual skin + fixed palette, not full original material or source shade truth',head)
 labels={'A':'A · geometric','B':'B · soft default','C':'C · soft half','D':'D · Laplacian'}
 for role,x0 in [('Willow',280),('Manju',930)]:
  for vi,(yaw,light) in enumerate([(0,45),(45,90)]):
   t(x0+vi*270,405,f'Yaw {yaw}° · light {light}°',body)
 for i,arm in enumerate(ARMS):
  y=440+i*157;t(20,y+18,labels[arm],head)
  for role,x0 in [('Willow',280),('Manju',930)]:
   for vi,(yaw,light) in enumerate([(0,45),(45,90)]):
    p=a.run/'renders'/f'{role}-{arm}-yaw{yaw}-light{light}.png';tile=Image.open(p).resize((150,150),Image.Resampling.NEAREST);im.paste(tile,(x0+vi*270,y))
   s=d['roles'][role]['summary'][arm]
   t(x0+160,y+40,f"stray {s['stray_mean']:.3f}",small,'#425d71')
   t(x0+160,y+75,f"nose {s['nose_shadow_mixed']}/{s['nose_shadow_observable']}",small,'#425d71')
 # Numeric summary, all 8×72 observations
 y=1080
 t(20,y,'Aggregate actual results (lower stray patches and jump are better; nose mixed events indicate retained normal-light relief)',head)
 t(20,y+35,'Role        A: geometric        B: default        C: half        D: Laplacian                  max 5° jump A→B',body)
 for i,role in enumerate(['Willow','Manju']):
  s=d['roles'][role]['summary'];vals=[s[z]['stray_mean'] for z in ARMS]
  t(20,y+67+i*30,f"{role:8s}      {vals[0]:.3f}                  {vals[1]:.3f}              {vals[2]:.3f}          {vals[3]:.3f}                        {s['A']['step_jump_max']:.3f} → {s['B']['step_jump_max']:.3f}",body)
 t(20,1210,'B improves Manju and smooths worst transitions; Willow B loses to Laplacian. Half strength is promising but requires a new held confirmation.',body)
 t(20,1242,'All actual P/I/material bytes unchanged; standard Three.js reload verified exact P/I/N for all eight GLBs. No cast-shadow or whole-face art claim.',small)
 im.save(a.out,quality=91,optimize=True)
 a.out.with_suffix('.provenance.json').write_text(json.dumps({'board_sha256':sha(a.out),'original_source_context':context,'results_sha256':sha(a.run/'results.json'),'native_loader_receipt_sha256':sha(a.run/'native-loader-receipt.json'),'fixed_diagnostic_examples':[{'yaw':0,'light':45},{'yaw':45,'light':90}]},indent=2))
if __name__=='__main__':main()
