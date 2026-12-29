"""Reporting-only join actual native eval and stock renderer evidence."""
import hashlib,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
D=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.load(open(D/'evaluation.json'));s=json.load(open(D/'stock-native-receipt.json'));fit=json.load(open(D/'fit-receipt.json'));im=Image.open(D/'private/stock.png').convert('RGB')
assert im.size==(1536,1152) and np.asarray(im).std()>10
for k,v in s.items():assert v['sha']==r['GLB_sha256'][k]
stock={k:{'sha256':v['sha'],'max_cpu_stock_readback_mm':max(q for z in v['states']for q in z['stock_CPU_mm'].values()),'native_bend_move_mm':v['native_bend_move_mm'],'return_mm':v['return_mm'],'joints':min(x['joints']for x in v['meshes'].values()),'actual_T':{n:x['T']for n,x in v['meshes'].items()}} for k,v in s.items()}
for k in 'AB':
 z=r['summary'][k];g=z.pop('gates_pending_stock');q=stock[k];g['G1_native_boundary_readback'] &= q['max_cpu_stock_readback_mm']<=.01 and q['native_bend_move_mm']>1 and q['return_mm']<=.002 and q['joints']==107 and q['actual_T']['C_armcover']==1824
 z['absolute_gates']=g;z['pass_count']=sum(g.values());z['gate_count']=len(g)
r['primary_verdict']='SCOPED_PASS'if r['summary']['B']['pass_count']==6 and all(r['comparative']['gates'].values())else 'REJECT'
r['stock_pending']=False;r['stock']=stock;r['stock_image_sha256']=sha(D/'private/stock.png');r['stock_receipt_sha256']=sha(D/'stock-native-receipt.json');r['evaluation_sha256']=sha(D/'evaluation.json');r['prereg_sha256']=sha(D/'prereg.sha256');r['candidate_freeze_sha256']=sha(D/'candidate-freeze.sha256')
r['visual_review']={'actual_stock_board_inspected':True,'scope':'Actual source/A/B native neutral and held pose standard GLTFLoader. A broad patch looks flattened at front/side and loses actual sleeve bulges; B restores real width/roundness and original curved outer contours. Bend90 and RaiseFlex still show original source and candidate folded geometry; numeric strict physical gates separate. No full clothing art or pose acceptance.'}
(D/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
o=Image.new('RGB',(1660,1278),(245,244,240));o.paste(im,(124,96));dr=ImageDraw.Draw(o);reg='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf';f=ImageFont.truetype(reg,17);b=ImageFont.truetype(bold,19);big=ImageFont.truetype(bold,26)
dr.text((12,9),'Q9/e3 actual sleeve half-wrap: strong known borders vs extra observed guide',font=big,fill=(28,36,44))
dr.text((14,46),'Matched 448 native patch triangles; 60 exact attachments. B uses 13 nonboundary visible guide nodes, 59 extra 2D marks.',font=f,fill=(40,53,62))
for i,t in enumerate(['Rest / −30°','Rest / 30°','Bend90 / 80°','RaiseFlex / axial tilt20°']):dr.text((135+i*384,73),t,font=b,fill=(37,46,56))
for j,t in enumerate(['SOURCE','A: COONS','B: GUIDE']):dr.text((8,100+384*j),t,font=b,fill=(44,54,64))
dr.text((14,1252),'Actual standard native GLTFLoader body + inner + full right sleeve; selected 448T blue. Extra jacket CPU physical/visibility context only.',font=f,fill=(40,53,62))
o.save(D/'actual-comparison.jpg',quality=94,subsampling=0)
print(r['primary_verdict'],r['summary'],r['comparative'])
