"""Reporting-only final native C score and label actual stock panels."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((D/'evaluation-c.json').read_text());s=json.loads((D/'stock-native-receipt.json').read_text());fit=json.loads((D/'fit-c-receipt.json').read_text())
im=Image.open(D/'private/stock.png').convert('RGB');assert im.size==(1536,1152) and np.asarray(im).std()>10
q={}
for k,p in s.items():
 assert p['sha']==r['native_glbs'][k]
 q[k]={'sha256':p['sha'],'stock_max_CPU_error_mm':max(z for x in p['states']for z in x['stock_to_cpu_max_mm'].values()),'shape_preview_weight_error':max(abs(w-v)for x in p['previewWeights'].values()for w,v in zip(x,[.65,.35])),'return_weight_error':max(abs(w)for x in p['returnWeights'].values()for w in x),'morph_names_exact':all(x['morphs']=={'Chest_L':0,'Spine_L':1}for x in p['meshes'].values()),'actual_triangles':[p['meshes']['body']['T'],p['meshes']['garment']['T']],'joints':min(x['joints']for x in p['meshes'].values())}
for scope in r['summary']:
 for k in ('B','C'):
  ss=r['summary'][scope][k];g=ss.pop('gates_without_stock');u=q[k];g['G1_readback'] &= u['stock_max_CPU_error_mm']<=.01 and u['actual_triangles']==[16732,3506] and u['joints']==107
  g['G7_morph_pose_stock']=g.pop('G7_morph_pose_pending_stock') and u['shape_preview_weight_error']<1e-6 and u['return_weight_error']==0 and u['morph_names_exact']
  ss['absolute_gates']=g;ss['pass_count']=sum(g.values());ss['gate_count']=len(g)
r['stock_pending']=False;r['stock']=q;r['stock_receipt_sha256']=sha(D/'stock-native-receipt.json');r['stock_image_sha256']=sha(D/'private/stock.png');r['evaluation_sha256']=sha(D/'evaluation-c.json');r['C_candidate_freeze_sha256']=sha(D/'candidate-freeze.sha256');r['C_prereg_sha256']=sha(D/'full-prereg.sha256');r['C_fit_elapsed_s']=fit['wall_s'];r['local_max_correction_mm']=fit['max_edit_mm']
r['visual_review']={'actual_native_stock_inspected':True,'scope':'Same source/B/C actual four new-state views, slight local navel difference, no obvious new broad visible silhouette/attachment mismatch. Existing folds source retained. Numeric physical gate independent.'}
r['verdict']='SCOPED_PASS'if all(r['summary'][scope]['C']['pass_count']==7 for scope in r['summary'])else 'REJECT'
(D/'result-c.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
o=Image.new('RGB',(1660,1278),(245,244,240));o.paste(im,(124,96));dr=ImageDraw.Draw(o)
fr='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';fb='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf';f=ImageFont.truetype(fr,17);b=ImageFont.truetype(fb,19);big=ImageFont.truetype(fb,26)
dr.text((12,9),'Q9/e6 C: actual native fitted garment local navel field / new held views',font=big,fill=(28,36,44))
dr.text((14,46),f"78 / 1814 actual local rows, same 3506T garment and 128 openings | one extra repair solve {fit['wall_s']:.3f} s",font=f,fill=(40,53,62))
for i,t in enumerate(['0.8+0.2 / front','0.8+0.8 / 45°','0.8+0.2 / half-bend / 90°','0.2+0.8 / half-side / 155°']):dr.text((135+384*i,73),t,font=b,fill=(37,46,56))
for j,t in enumerate(['SOURCE','B: BIND','C: LOCAL']):dr.text((8,100+384*j),t,font=b,fill=(44,54,64))
dr.text((14,1252),'Actual standard glTF native owner materials; original body, topology, openings, UV and rig retained; no model file distributed.',font=f,fill=(40,53,62))
o.save(D/'actual-comparison-c.jpg',quality=94,subsampling=0)
print(r['verdict']);print(json.dumps(r['summary'],indent=2))
