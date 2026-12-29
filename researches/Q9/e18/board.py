"""Actual source/local baseline and new held native fields on fixed cameras."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;E=D/'evaluation';r=json.load(open(E/'result.json'));f=json.load(open(D/'C-fit-receipt.json'));stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,960)and np.asarray(stock).std()>10
sr=json.load(open(D/'stock-native-receipt.json'));assert all(sr[k]['triangles']==(1160 if k=='truth'else 498)and sr[k]['joints']==60 and sr[k]['actual_pose']['moved']>0 for k in ['truth','A','C'])
names=['source','A','C'];labs=['Native actual source | 1160T','A | coarse prior patch 498T','C | local anatomy fields 498T'];font=lambda x:ImageFont.load_default(size=x)
def board(path,rows,title,subtitle):
 sz=302;w=3*sz+16;h=99+len(rows)*(sz+24)+161;im=Image.new('RGB',(w,h),'#f7f4ee');d=ImageDraw.Draw(im);d.text((10,8),title,font=font(24),fill='#203240');d.text((10,43),subtitle,font=font(13),fill='#465968')
 for j,k in enumerate(names):
  x=8+j*sz;d.text((x,75),labs[j],font=font(16),fill='#203240')
  for y0,(state,mode,i,label)in enumerate(rows):
   y=99+y0*(sz+24)
   if j==0:d.text((10,y+2),label,font=font(14),fill='#203240')
   p=stock.crop((i*320,j*320,(i+1)*320,(j+1)*320))if mode=='stock'else Image.open(E/f'{k}-{state}-{i}-{mode}.png').convert('RGB')
   im.paste(p.resize((sz,sz),Image.Resampling.LANCZOS),(x,y+23))
  y=103+len(rows)*(sz+24);a=r['anatomy'][k];d.text((x,y),f"Chest contrast {a['chest_bilateral_minus_midline_depth_mm']:+.2f} mm",font=font(15),fill='#203240')
  d.text((x,y+23),f"Navel depression {a['navel_ring_minus_center_depth_mm']:+.2f} mm",font=font(15),fill='#203240')
  if k!='source':
   z=r['aggregate'][k];d.text((x,y+46),f"True RMS {z['rest_RMS_mm']:.3f} mm | held depth {z['held_mean_depth_RMS_mm']:.3f} mm",font=font(14),fill='#203240')
   d.text((x,y+69),f"Seam dihedral P95 {r['native'][k]['actual_rest_geometric_seam']['p95_geometric_join_dihedral_deg']:.1f}°",font=font(14),fill='#203240')
   d.text((x,y+91),'9/9 absolute, C 6/7 comparison FAIL'if k=='C'else'9/9 absolute | 0 proper self/context',font=font(14),fill='#882b2a'if k=='C'else'#203240')
  else:d.text((x,y+46),'Original context/physical 0 pairs',font=font(14),fill='#203240')
 d.text((10,h-26),'C improves actual local relief and RMS, but 19.74% held-depth gain misses the 20% gate; seam not artist-ready.',font=font(13),fill='#203240');im.save(path,quality=93,subsampling=0)
board(D/'actual-user-board.jpg',[('rest','context-clay',2,'Held actual source and patch front -18°'),('rest','context-clay',0,'Held true oblique -42°/+18°'),('rest','stock',2,'Actual native full-context diagnostic bend')],'Local anatomy fields on a real source-supported prior','Same real native rim, same 498T, common rig/weights. Only one 0.47s signed local depth correction.')
board(D/'actual-full-board.jpg',[('rest','context-clay',2,'Actual held front -18°'),('rest','context-wire',2,'Actual native local wire'),('rest','context-clay',0,'Actual held -42°/+18°'),('rest','context-clay',1,'Actual held +42°/-12°'),('bend_full','stock',2,'Actual ordinary native bend'),('side_full','stock',3,'Actual ordinary native side flex')],'Measured anatomy on an unchanged real body context','Native source outside disk and all rim P/W exact. C local shape improvement, still no final promotion.')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();(D/'visual-receipt.json').write_text(json.dumps({'scope':'Actual neutral CC0 native source/context clay/ordinary stock, A and C actual private meshes; same native rig and fixed camera. Actual source technical anatomy, no final role acceptance.','native_reader':sr,'stock_sha':sha(D/'stock.png'),'boards':{p.name:sha(p)for p in[D/'actual-user-board.jpg',D/'actual-full-board.jpg']}},indent=2)+'\n')
