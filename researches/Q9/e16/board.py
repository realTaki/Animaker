import sys,json,hashlib,importlib.util
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
D=Path(__file__).resolve().parent;E=D/'evaluation';r=json.load(open(E/'result.json'));a=json.load(open(D/'attribution.json'));s=json.load(open(D/'stock-native-receipt.json'));stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,960)and np.asarray(stock).std()>10
names=['source','A','B'];labs=['Actual source | 660T','A | general reduction 464T','B | joint-band protection 464T'];font=lambda x:ImageFont.load_default(size=x);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(s[n]['T']==(16704 if n=='source'else 16508)and s[n]['joints']==60 and s[n]['morphs']==98 and s[n]['normalMap'] and s[n]['actual_110']['moved']>0 for n in names)
def board(p,rows,title,subtitle):
 n=290;w=3*n+16;h=90+len(rows)*(n+24)+155;im=Image.new('RGB',(w,h),'#f7f4ee');draw=ImageDraw.Draw(im)
 draw.text((12,8),title,font=font(24),fill='#203240');draw.text((12,40),subtitle,font=font(13),fill='#465968')
 for j,name in enumerate(names):
  x=8+j*n;draw.text((x,69),labs[j],font=font(16),fill='#203240')
  for k,(mode,angle,v,label) in enumerate(rows):
   y=90+k*(n+24)
   if j==0:draw.text((8,y+1),label,font=font(15),fill='#203240')
   f=stock.crop((320*v,320*j,320*(v+1),320*(j+1)))if mode=='stock'else Image.open(E/'frames'/f'{name}-{angle}-{v}-{mode}.png').convert('RGB')
   im.paste(f.resize((n,n),Image.Resampling.LANCZOS),(x,y+24))
  y=96+len(rows)*(n+24)
  if name=='source':
   draw.text((x,y),'Original source 16,704T',font=font(15),fill='#203240')
   draw.text((x,y+23),'Knee band: all 202 faces',font=font(15),fill='#203240')
   draw.text((x,y+46),'ROI crossings at 90 / 110:',font=font(14),fill='#203240')
   draw.text((x,y+66),'55 / 69 (source legacy)',font=font(15),fill='#882b2a')
  else:
   z=r['aggregate'][name];draw.text((x,y),f"Rest RMS {z['rest_RMS_mm']:.3f} mm",font=font(15),fill='#203240')
   draw.text((x,y+23),f"Flex RMS {z['mean_flex_RMS_mm']:.3f} mm",font=font(15),fill='#203240')
   draw.text((x,y+46),f"Knee band exact: {a[name]['joint_band']['retained_exact_directed_T']}/202",font=font(15),fill='#203240')
   draw.text((x,y+66),f"New pair occurrences: {z['new_pair_occurrences']} | FAIL",font=font(15),fill='#882b2a')
 draw.text((12,h-28),'Same native body/rig, exact unchanged outside. No clear visible superiority; new actual proper pairs reject both.',font=font(14),fill='#203240');im.save(p,quality=92,subsampling=0)
board(D/'actual-user-board.jpg',[('wire','0',0,'Actual rest wire, isolated local region'),('clay','90',2,'Actual native 90° flex clay'),('stock','110',3,'Actual standard native 110° full-body context')],'Can preserving knee loops improve reduction?','Same source and 29.7% local reduction; B keeps all 202 native band triangles, same 464T.')
board(D/'actual-full-board.jpg',[('clay','0',2,'Actual rest local clay 115°'),('wire','0',0,'Actual rest local wire 25°'),('clay','60',2,'Actual native 60° clay'),('clay','90',2,'Actual native 90° clay'),('wire','110',4,'Actual native 110° wire 45/+22°'),('stock','110',3,'Actual native full-body context 110°')],'Real source joint-loop reduction: shape and motion','Both 8/9 absolute numerical gates; both violate zero new source-face ID contacts. B only 1/4 comparison.')
# Show actual newly witnessed facets in fixed native full-90 view; use source-face lineage to locate actual triangles.
m=np.load(D/'masks-private.npz');M=m['frame'];center=m['center'];E14=Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('ren',E14/'render-common.py');ren=importlib.util.module_from_spec(spec);spec.loader.exec_module(ren);ren.S=512;ren.span=.24;ren.center=np.zeros(3)
sz=315;im=Image.new('RGB',(sz*2+20,sz+96),'#f7f4ee');draw=ImageDraw.Draw(im);draw.text((10,10),'Actual newly intersecting face witnesses, full knee 90°',font=font(20),fill='#882b2a');draw.text((10,38),'X-ray projection; not visibility or collision severity. Source ID lineage, some triangles remapped.',font=font(12),fill='#203240')
for i,n in enumerate('AB'):
 p=np.load(E/f'{n}-90-posed-private.npz');pp=np.load(E/'90-pairs-private.npz')[n+'_new'];ids=p['face_ids'];fidx=np.searchsorted(ids,np.unique(pp));assert np.array_equal(ids[fidx],np.unique(pp))
 b=Image.open(E/'frames'/f'{n}-90-2-clay.png').convert('RGBA');overlay=Image.new('RGBA',b.size);od=ImageDraw.Draw(overlay);X,_=ren.project((p['P']-center)@M,115,0)
 for j in fidx:od.polygon([tuple(x)for x in X[p['F'][j],:2]],fill=(230,30,20,45),outline=(200,25,15,160),width=1)
 x=10+i*sz;draw.text((x,66),f'{n}: {len(pp)} new source-face pairs',font=font(15),fill='#882b2a');im.paste(Image.alpha_composite(b,overlay).convert('RGB').resize((sz,sz),Image.Resampling.LANCZOS),(x,87))
im.save(D/'actual-contact-witness.jpg',quality=93,subsampling=0)
v={'actual_stock_sha':sha(D/'stock.png'),'standard_native_receipt_sha':sha(D/'stock-native-receipt.json'),'boards':{p.name:sha(p)for p in [D/'actual-user-board.jpg',D/'actual-full-board.jpg',D/'actual-contact-witness.jpg']},'source_A_B_actual_reader':s}
(D/'visual-readback.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
