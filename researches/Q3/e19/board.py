"""Private graphics + scalar-only export receipt; do not publish source/derivative graphics."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;E=D/'evaluation';r=json.load(open(E/'result.json'));f=json.load(open(D/'fit-receipt.json'));stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,960)and np.asarray(stock).std()>10
n=282;names=['source','A','B'];fonts=lambda z:ImageFont.load_default(size=z)
def board(path,rows,title,subtitle):
 w=3*n+16;h=104+len(rows)*(n+24)+144;im=Image.new('RGB',(w,h),'#f7f4ee');d=ImageDraw.Draw(im);d.text((10,8),title,font=fonts(21),fill='#203240');d.text((10,38),subtitle,font=fonts(12),fill='#203240')
 for i,k in enumerate(names):
  x=8+i*n;d.text((x,72),['Actual native Karyl 986T','A | direct cubic 960T','B | analytic phase 960T'][i],font=fonts(16),fill='#203240')
  for j,(mode,v,label)in enumerate(rows):
   y=103+j*(n+24)
   if i==0:d.text((10,y+2),label,font=fonts(14),fill='#203240')
   p=stock.crop((320*v,320*i,320*(v+1),320*(i+1)))if mode=='stock'else Image.open(E/f'{k}-{v}-{mode}.png').convert('RGB')
   im.paste(p.resize((n,n),Image.Resampling.LANCZOS),(x,y+24))
  y=108+len(rows)*(n+24)
  if k=='source':
   d.text((x,y),'Actual source phase: -2.989 turns',font=fonts(13),fill='#203240')
   d.text((x,y+22),'2 self / 710 context pairs',font=fonts(14),fill='#882b2a')
  else:
   a=r['arms'][k];g=a['gates'];p=a['phase'];d.text((x,y),f"Held IoU {g['mean_IoU']*100:.2f}% | {g['count']}/8 FAIL",font=fonts(14),fill='#882b2a')
   d.text((x,y+22),f"RMS {a['surface']['source_to_candidate_RMS_mm']:.2f} mm | phase {p['mean_wrapped_phase_deg']:.2f}°",font=fonts(14),fill='#203240')
   d.text((x,y+44),f"Turns {p['candidate_turns']:.3f} | gap {g['mean_gap_preservation']*100:.2f}%",font=fonts(14),fill='#203240')
   d.text((x,y+66),f"0 self / {a['actual_context_pairs']} context | fit {f['arms'][k]['fit_wall_seconds']:.2f}s",font=fonts(14),fill='#882b2a')
 d.text((10,h-27),'Private source/derivative geometry. Relative source contacts not whole-groom clearance; single actual curl.',font=fonts(12),fill='#203240');im.save(path,quality=93,subsampling=0)
board(D/'private-user-board.jpg',[('clay',0,'Held 25° actual source/mesh clay'),('clay',2,'Held 115° actual source/mesh clay'),('wire',4,'Held 45/+22° actual wire')],'Can a reusable spiral phase guide improve real curl?','Actual native source, four level mask observations; same closed 960T output and fixed section policy.')
board(D/'private-full-board.jpg',[('clay',0,'Held 25° clay'),('clay',1,'Held 70° clay'),('clay',2,'Held 115° clay'),('clay',3,'Held 160° clay'),('wire',4,'Held 45/+22° wire'),('stock',3,'Actual ordinary native standard loader')],'Karyl real source spiral: fixed-camera held comparison','A generic direct cubic guide performs better. B pitch/taper constrained helix misses turns, both failed.')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();stockr=json.load(open(D/'stock-native-receipt.json'));pub={}
for k,v in stockr.items():
 assert v['finite']and v['triangles']==(986 if k=='source'else 960);pub[k]={i:q for i,q in v.items()if i not in ['bboxMin','bboxMax']}
v={'scope':'Actual native ordinary standard GLTFLoader; neutral diagnostic source copy and independent candidates only private. Scalar counts only; original source and model-image data withheld from archive.','native_scalar':pub,'private_stock_sha':sha(D/'stock.png'),'private_standard_receipt_sha':sha(D/'stock-native-receipt.json'),'private_actual_board_sha':{p.name:sha(p)for p in[D/'private-user-board.jpg',D/'private-full-board.jpg']}}
(D/'visual-public-receipt.json').write_text(json.dumps(v,indent=2)+'\n')
