"""Actual matching A/B/C source, same local held/stock/native views."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;AB=Path(sys.argv[1]);r=json.load(open(D/'evaluation/result.json'));a=json.load(open(AB/'evaluation/result.json'));t=json.load(open(D/'fit-receipt.json'));f=json.load(open(AB/'fit-receipt.json'));font=lambda n:ImageFont.load_default(size=n);stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,1280)and np.asarray(stock).std()>10
names=['Actual source 336T','A direct low 464T','B dense->low 464T','C existing base 464T'];keys=['truth','A','B','C'];fitsecs={'A':f['arms']['A']['arm_total_wall_seconds'],'B':f['arms']['B']['arm_total_wall_seconds'],'C':t['total_wall_seconds']};meas={**a['gates'],'C':r['gates']}
def board(path,rows,title,subtitle):
 n=268;w=4*n+20;h=100+len(rows)*(n+24)+120;im=Image.new('RGB',(w,h),'#f7f4ee');d=ImageDraw.Draw(im);d.text((12,8),title,font=font(25),fill='#203240');d.text((12,40),subtitle,font=font(14),fill='#465968')
 for j,nm in enumerate(names):
  x=8+j*n;d.text((x,75),nm,font=font(16),fill='#203240')
  for k,(mode,s,i,label)in enumerate(rows):
   y=100+k*(n+24)
   if j==0:d.text((10,y+3),label,font=font(15),fill='#203240')
   if mode=='stock':p=stock.crop((320*i,320*j,320*(i+1),320*(j+1)))
   else:p=Image.open((D if j==3 else AB)/'evaluation'/f'{keys[j]}-{s}-{i}-{mode}.png').convert('RGB')
   im.paste(p.resize((n,n),Image.Resampling.LANCZOS),(x,y+24))
  y=100+len(rows)*(n+24)+7
  if j==0:d.text((x,y),'Known actual native source',font=font(15),fill='#203240')
  else:
   q=meas[keys[j]];d.text((x,y),f"Local 5-pose RMS {q['all_state_mean_RMS_mm']:.3f} mm",font=font(16),fill='#203240');d.text((x,y+23),f"Five held rest masks {q['rest_mean_IoU']*100:.2f}%",font=font(15),fill='#203240');d.text((x,y+44),f"Fit wall {fitsecs[keys[j]]:.2f}s | {q['pass_count']}/8",font=font(15),fill='#203240')
 d.text((10,h-36),'Same observation-only source masks, exact cuff and rig, same final T/skin weights. C circular base field misses cross-section shape.',font=font(15),fill='#203240')
 im.save(path,quality=92,subsampling=0)
board(D/'actual-user-board.jpg',[('clay','rest',2,'Actual held rest 115 deg - geometric clay'),('wire','rest',2,'Actual held rest 115 deg - wire'),('stock','',2,'Actual native full 60 deg flex')],'Three actual modeling routes | same final face budget','Known native source; A direct low, B high shape first, C uses existing shared body arm field with observed girth adaptation.')
board(D/'actual-full-board.jpg',[('clay','rest',0,'Actual held rest 25 deg - geometric clay'),('clay','rest',2,'Actual held rest 115 deg - geometric clay'),('wire','rest',2,'Actual held rest 115 deg - wire'),('clay','rest',4,'Actual held 45/+22 - geometric clay'),('clay','Elbow60_1',0,'Actual held full 60 deg - geometric clay'),('clay','Elbow90_1',2,'Actual held full 90 deg - geometric clay')],'Actual native route comparison | same observed input and 464T','A and B pass scoped gates, C existing base-parametric route fails visual and true shape gates; same native cuffs and all physical samples safe.')
