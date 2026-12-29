"""Actual before/after native field correction: same saved source/candidate captures."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;AB=Path(sys.argv[1]);C=Path(sys.argv[2]);r=json.load(open(D/'evaluation/result.json'));cmp=json.load(open(D/'evaluation/comparison.json'))
md=[json.load(open(root/'fit-receipt.json'))for root in [AB,C,D]];fitsecs={'A':md[0]['arms']['A']['arm_total_wall_seconds'],'B':md[0]['arms']['B']['arm_total_wall_seconds'],'C':md[1]['total_wall_seconds'],'D':md[2]['total_wall_seconds']}
font=lambda n:ImageFont.load_default(size=n)
names={'truth':'Actual source 336T','A':'A direct low 464T','B':'B dense->low 464T','C':'C scalar base 464T','D':'D adapted base 464T'}
keys=list(names);dirs={'truth':AB,'A':AB,'B':AB,'C':C,'D':D}
stock=Image.open(D/'stock.png').convert('RGB');assert stock.size==(1280,1600) and np.asarray(stock).std()>10
prior=Image.open(C/'stock.png').convert('RGB');ss=np.asarray(stock);pp=np.asarray(prior);sr=json.load(open(D/'stock-native-receipt.json'));pr=json.load(open(C/'stock-native-receipt.json'))
exact={k:{'exact_stock_RGB':bool(np.array_equal(ss[i*320:(i+1)*320],pp[i*320:(i+1)*320])),'exact_native_receipt':sr[k]==pr[k]}for i,k in enumerate(keys[:4])};assert all(all(v.values())for v in exact.values())
old_field=json.load(open(C/'field-candidates.json'));new_field=json.load(open(D/'field-candidates.json'))
oldprops=old_field['proposals'];newprops=new_field['proposals'];fields_equal=bool(len(oldprops)==len(newprops)==13 and all(all(a[k]==b[k] for k in a if k!='field_ms')for a,b in zip(oldprops,newprops)))
assert fields_equal
# This is an x-ray projection of actual proper triangle pair witnesses, not a visibility assertion.
q=np.load(D/'evaluation/D-Elbow90_1-physical.npz');P,F,pair=q['P'],q['F'],q['pairs'];assert len(pair)==15
sp=importlib.util.spec_from_file_location('renderer',AB/'render-common.py');ren=importlib.util.module_from_spec(sp);sp.loader.exec_module(ren)
bad=np.unique(pair);views=[]
for i in [0,2,4]:
 b=Image.open(D/'evaluation'/f'D-Elbow90_1-{i}-clay.png').convert('RGB');overlay=Image.new('RGBA',b.size);draw=ImageDraw.Draw(overlay);X,_=ren.project(P,*ren.held[i])
 for j in bad:draw.polygon([tuple(x) for x in X[F[j],:2]],fill=(230,35,20,45),outline=(200,25,15,150),width=1)
 b=Image.alpha_composite(b.convert('RGBA'),overlay).convert('RGB');views.append(b)
w=3*288+20;im=Image.new('RGB',(w,380),'#f7f4ee');d=ImageDraw.Draw(im);d.text((12,9),'D full 90-degree bend: actual 15 strict triangle pairs',font=font(22),fill='#882b2a')
d.text((12,39),'X-ray projection of witnessed facets (not a visible-occlusion claim). Source 25; A/B/C 0.',font=font(14),fill='#203240')
for k,v in enumerate(views):im.paste(v.resize((288,288),Image.Resampling.LANCZOS),(10+k*288,70))
im.save(D/'actual-contact-witness.jpg',quality=93,subsampling=0)
def board(path,cols,rows,title,subtitle):
 n=258;w=len(cols)*n+16;h=101+len(rows)*(n+23)+142;im=Image.new('RGB',(w,h),'#f7f4ee');d=ImageDraw.Draw(im)
 d.text((12,8),title,font=font(24),fill='#203240');d.text((12,40),subtitle,font=font(14),fill='#465968')
 for j,key in enumerate(cols):
  x=8+j*n;d.text((x,73),names[key],font=font(17),fill='#203240')
  for k,(mode,s,i,label) in enumerate(rows):
   y=101+k*(n+23)
   if j==0:d.text((10,y+2),label,font=font(14),fill='#203240')
   if mode=='stock':m=keys.index(key);p=stock.crop((320*i,320*m,320*(i+1),320*(m+1)))
   else:p=Image.open(dirs[key]/'evaluation'/f'{key}-{s}-{i}-{mode}.png').convert('RGB')
   im.paste(p.resize((n,n),Image.Resampling.LANCZOS),(x,y+23))
  y=104+len(rows)*(n+23)
  if key=='truth':d.text((x,y),'Known actual native geometry',font=font(15),fill='#203240');d.text((x,y+23),'Full 90: 25 strict pairs',font=font(15),fill='#882b2a')
  else:
   q=cmp[key];d.text((x,y),f"5-pose RMS {q['all_state_mean_RMS_mm']:.3f} mm",font=font(16),fill='#203240')
   d.text((x,y+23),f"Five held rest masks {q['rest_mean_IoU']*100:.2f}%",font=font(15),fill='#203240')
   d.text((x,y+46),f"Fit {fitsecs[key]:.2f}s | {q['pass_count']}/8 numeric",font=font(15),fill='#203240')
   d.text((x,y+69),'Full 90: 15 strict pairs' if key=='D' else 'Full 90: 0 strict pairs',font=font(15),fill='#882b2a' if key=='D' else '#203240')
 d.text((10,h-28),'D improves C, but still above A shape error and introduces a native full-bend contact. Local engineering evidence.',font=font(14),fill='#203240')
 im.save(path,quality=92,subsampling=0)
board(D/'actual-user-board.jpg',['truth','A','C','D'],[('clay','rest',2,'Held 115 deg: actual rest geometry'),('stock','',0,'Native consumer: same rest camera'),('stock','',3,'Native consumer: full 90-degree bend')],'Repair a reusable native arm field','Same four observed source views, exact cuff and rig, same 464T. D adds observed center and two-axis stretch.')
board(D/'actual-full-board.jpg',keys,[('clay','rest',0,'Held 25 deg clay'),('clay','rest',2,'Held 115 deg clay'),('wire','rest',2,'Held 115 deg wire'),('clay','rest',4,'Held 45/+22 deg clay'),('stock','',2,'Actual native full 60 deg'),('stock','',3,'Actual native full 90 deg')],'Four actual modeling routes','Source vs direct low, dense then low, existing scalar base and center/anisotropy-adapted exact native field.')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();v={'scope':'Real matched previous native source/A/B/C and new D; reuse previous held source data. Actual true native mesh and consumer. Strict 15 contact facets x-ray not visibility.','actual_unmodified_C_field_proposals_equal_excluding_timing':fields_equal,'prior_native_rows_exact':exact,'actual_native_D':sr['D'],'stock_sha':sha(D/'stock.png'),'actual_full90_pair_count':len(pair),'actual_full90_unique_facets':len(bad),'boards':{p.name:sha(p)for p in [D/'actual-user-board.jpg',D/'actual-full-board.jpg',D/'actual-contact-witness.jpg']}}
(D/'visual-readback.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
