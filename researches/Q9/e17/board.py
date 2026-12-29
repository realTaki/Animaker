import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import render
D=Path(__file__).resolve().parent;E=D/'evaluation';r=json.load(open(E/'result.json'));f=json.load(open(D/'fit-receipt.json'));c=json.load(open(D/'contact-summary.json'));cfg=json.load(open(D/'observation/packet.json'));stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,960) and np.asarray(stock).std()>10
sr=json.load(open(D/'stock-native-receipt.json'));assert all(sr[k]['triangles']==(3198 if k=='truth'else 1658)and sr[k]['joints']==60 and sr[k]['actual_pose']['moved']>0 for k in ['truth','A','B'])
names=['source','A','B'];labs=['Native source torso | 3198T','A | elliptical sections 1658T','B | asymmetric support 1658T'];font=lambda x:ImageFont.load_default(size=x)
def board(path,rows,title,subtitle):
 sz=288;w=3*sz+16;h=98+len(rows)*(sz+24)+130;im=Image.new('RGB',(w,h),'#f7f4ee');d=ImageDraw.Draw(im);d.text((10,8),title,font=font(24),fill='#203240');d.text((10,43),subtitle,font=font(13),fill='#465968')
 for j,k in enumerate(names):
  x=8+j*sz;d.text((x,75),labs[j],font=font(16),fill='#203240')
  for y0,(state,mode,i,label)in enumerate(rows):
   y=98+y0*(sz+24)
   if j==0:d.text((10,y+2),label,font=font(14),fill='#203240')
   p=stock.crop((i*320,j*320,(i+1)*320,(j+1)*320))if mode=='stock'else Image.open(E/f'{k}-{state}-{i}-{mode}.png').convert('RGB')
   im.paste(p.resize((sz,sz),Image.Resampling.LANCZOS),(x,y+23))
  y=102+len(rows)*(sz+24)
  if k=='source':d.text((x,y),'Actual source: cuff context0',font=font(15),fill='#203240');d.text((x,y+22),'Original anatomical detail',font=font(14),fill='#203240')
  else:
   z=r['aggregate'][k];d.text((x,y),f"True rest RMS {z['rest_RMS_mm']:.3f} mm",font=font(15),fill='#203240')
   d.text((x,y+22),f"Held rest IoU {100*z['mean_rest_IoU']:.2f}% | {z['count']}/8 FAIL",font=font(14),fill='#882b2a')
   d.text((x,y+44),f"Native flex RMS {z['mean_flex_RMS_mm']:.3f} mm",font=font(14),fill='#203240')
   d.text((x,y+66),f"Context crossings {c[k]['rest_pair_count']} each state",font=font(14),fill='#882b2a')
 d.text((10,h-26),'Exact cuffs and nearly matched silhouettes still miss anatomical surface relief and cause seam penetration.',font=font(13),fill='#203240');im.save(path,quality=93,subsampling=0)
board(D/'actual-user-board.jpg',[('rest','clay',0,'Actual held source/candidate rest 15°'),('rest','clay',2,'Actual held rest 105°'),('rest','stock',0,'Actual native ordinary full-context rest')],'Can an asymmetric body sweep solve torso anatomy?','Real CC0 source; same six observed masks, 1658T, exact known native cuffs and rig. Both convex section models.')
board(D/'actual-full-board.jpg',[('rest','clay',0,'Actual held rest 15°'),('rest','clay',1,'Actual held rest 65°'),('rest','wire',2,'Actual held rest 105° wire'),('rest','clay',4,'Actual held 35/+20°'),('bend_full','stock',2,'Native full-context diagnostic bend'),('side_full','stock',3,'Native full-context diagnostic side flex')],'Observed torso cross-section family comparison','Actual source shape and native rig; high silhouette IoU but anatomical surface relief and seam physical gates reject.')
# Actual rest witness facets in lower cuff. A x-ray projection, not visible clearance.
sz=320;im=Image.new('RGB',(2*sz+20,sz+78),'#f7f4ee');d=ImageDraw.Draw(im);d.text((10,9),'Actual lower cuff context intersections, rest',font=font(22),fill='#882b2a');d.text((10,36),'Exact pair IDs persist across every sample; x-ray on true candidate facets.',font=font(13),fill='#203240')
for j,k in enumerate('AB'):
 p=np.load(E/f'{k}-rest-physical.npz');u=np.unique(p['context_pairs'][:,0]);X,_=render.project(p['P'],15,0,cfg['span_m'],cfg['res'])
 b=Image.open(E/f'{k}-rest-0-clay.png').convert('RGBA');o=Image.new('RGBA',b.size);dr=ImageDraw.Draw(o)
 for a in u:dr.polygon([tuple(q)for q in X[p['F'][a],:2]],fill=(220,20,20,55),outline=(205,15,15,200),width=2)
 x=10+j*sz;d.text((x,60),f'{k}: {c[k]["rest_pair_count"]} pairs, all 3 facets touch lower cuff',font=font(13),fill='#882b2a');im.paste(Image.alpha_composite(b,o).convert('RGB').resize((sz,sz)),(x,78))
im.save(D/'actual-contact-witness.jpg',quality=93,subsampling=0)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(D/'visual-receipt.json').write_text(json.dumps({'scope':'Actual neutral diagnostic source original CC0 subset and reconstructed copies, no raw geometry transferred. Actual stock full context and isolated held clay/wire, source sex anatomy technical nonart pass.','native_reader':sr,'stock_sha':sha(D/'stock.png'),'boards':{p.name:sha(p)for p in[D/'actual-user-board.jpg',D/'actual-full-board.jpg',D/'actual-contact-witness.jpg']}},indent=2)+'\n')
