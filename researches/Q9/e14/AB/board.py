"""Actual source / direct low / dense pretransfer / final retopo, fixed held cameras."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;E=D/'evaluation';r=json.load(open(E/'result.json'));f=json.load(open(D/'fit-receipt.json'));dense=json.load(open(D/'B-dense-receipt.json'));font=lambda x:ImageFont.load_default(size=x);stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,1280)and np.asarray(stock).std()>10
names=['Actual source 336T','A direct low 464T','B dense sculpt 6,832T','B final retopo 464T'];keys=['truth','A','B-dense','B']
def canvas(w,h,title,sub):
 im=Image.new('RGB',(w,h),'#f7f4ee');d=ImageDraw.Draw(im);d.text((12,8),title,font=font(25),fill='#203240');d.text((12,40),sub,font=font(14),fill='#465968');return im,d
n=260;w=4*n+20;rows=[('stock',0,'Native GLB standard loader | rest rotation 25'),('clay',2,'Actual held rest 115 deg | geometric clay'),('wire',2,'Actual held rest 115 deg | visible triangles'),('clay',4,'Actual held rest 45 / +22 deg | geometric clay'),('stock',3,'Native GLB standard mixer | actual full 90-deg elbow flex')];h=100+len(rows)*(n+24)+106;im,d=canvas(w,h,'Direct low cage vs genuinely dense sculpt, then retopology','Same four actual source silhouettes, actual known native cuffs and bind rig, same 464T final, thirteen proposals each.')
for j,nm in enumerate(names):
 x=8+j*n;d.text((x,74),nm,font=font(16),fill='#203240')
 for k,(mode,idx,label)in enumerate(rows):
  y=100+k*(n+24)
  if j==0:d.text((10,y+4),label,font=font(15),fill='#203240')
  if mode=='stock':p=stock.crop((320*idx,320*j,320*(idx+1),320*(j+1)))
  else:p=Image.open(E/f'{keys[j]}-rest-{idx}-{mode}.png').convert('RGB')
  im.paste(p.resize((n,n),Image.Resampling.LANCZOS),(x,y+24))
 y=100+len(rows)*(n+24)+7
 if j==0:d.text((x,y),'Original true native geometry',font=font(15),fill='#203240')
 elif j==2:
  a=r['dense']['rest_source_surface'];d.text((x,y),f"Rest RMS {a['source_to_candidate_RMS_mm']:.3f} mm",font=font(15),fill='#203240');d.text((x,y+22),f"Dense sculpt {dense['dense_sculpt_wall_seconds']:.3f} s",font=font(15),fill='#203240')
 else:
  a=r['gates'][keys[j]];d.text((x,y),f"5-state RMS {a['all_state_mean_RMS_mm']:.3f} mm",font=font(15),fill='#203240');d.text((x,y+22),f"Fit wall {f['arms'][keys[j]]['arm_total_wall_seconds']:.2f} s",font=font(15),fill='#203240')
 d.text((10,h-27),'Both low arms 8/8 numeric gates. Dense-first incremental superiority fails; no model or GPU used.',font=font(16),fill='#203240')
im.save(D/'actual-workflow-board.jpg',quality=91,subsampling=0)
# Actual held pose visual, no dense-pose numeric claim.
n=300;w=n*3+20;rows=[('rest',0,'Actual held 25 rest'),('Elbow60_1',0,'Actual held 25 full 60 deg'),('Elbow90_1',2,'Actual held 115 full 90 deg')];h=93+len(rows)*2*(n+23)+45;im,d=canvas(w,h,'Actual native elbow deformation','Known native two cuff interfaces and same fixed skin-weight interpolation; no original hidden weights supplied.')
for j,nm in enumerate(['truth','A','B']):
 x=8+j*n;d.text((x,67),{'truth':names[0],'A':names[1],'B':names[3]}[nm],font=font(16),fill='#203240')
 for k,(st,i,label)in enumerate(rows):
  for z,mode in enumerate(('clay','wire')):
   y=93+(2*k+z)*(n+23)
   if j==0:d.text((10,y+3),label+' / '+mode,font=font(15),fill='#203240')
   p=Image.open(E/f'{nm}-{st}-{i}-{mode}.png').convert('RGB');im.paste(p.resize((n,n),Image.Resampling.LANCZOS),(x,y+23))
d.text((10,h-29),'Source strict pairs full 60/90 = 10/25; both reconstructed low arms 0 at every sampled pose.',font=font(14),fill='#203240');im.save(D/'actual-pose-board.jpg',quality=91,subsampling=0)
# Compact actual workflow user board
n=270;w=4*n+20;h=103+3*(n+24)+118;im,d=canvas(w,h,'High-detail sculpt first did not improve this elbow','Real native source. Both use same observed input, exact cuff and 464T final budget. B high carrier 14.72x denser.')
for j,nm in enumerate(names):
 x=8+j*n;d.text((x,75),nm,font=font(15),fill='#203240')
 for k,(mode,i,label)in enumerate([('clay',2,'Actual held clay / rest'),('wire',2,'Actual held wire / rest'),('stock',2,'Actual native full 60 deg flex')]):
  y=103+k*(n+24)
  if j==0:d.text((10,y+3),label,font=font(15),fill='#203240')
  p=stock.crop((320*i,320*j,320*(i+1),320*(j+1)))if mode=='stock'else Image.open(E/f'{keys[j]}-rest-{i}-{mode}.png').convert('RGB');im.paste(p.resize((n,n),Image.Resampling.LANCZOS),(x,y+24))
 y=103+3*(n+24)+7
 if j in (1,3):
  z=r['gates'][keys[j]];d.text((x,y),f"Mean RMS {z['all_state_mean_RMS_mm']:.3f} mm",font=font(16),fill='#203240');d.text((x,y+25),f"Fit wall {f['arms'][keys[j]]['arm_total_wall_seconds']:.2f}s",font=font(15),fill='#203240')
 elif j==2:d.text((x,y),f"Actual dense rest RMS {r['dense']['rest_source_surface']['source_to_candidate_RMS_mm']:.3f}mm",font=font(15),fill='#203240')
 else:d.text((x,y),'Actual source native',font=font(15),fill='#203240')
d.text((10,y+56),'Both low arms pass; dense route loses some of its rest-shape benefit in the low retopo and is not measurably better.',font=font(15),fill='#203240');d.text((10,y+80),'No source shape supplied to fit; actual source cuff and rig shared. Cut ends intentionally open.',font=font(14),fill='#203240');im.save(D/'actual-user-board.jpg',quality=92,subsampling=0)
