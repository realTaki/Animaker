"""Reporting-only join of immutable evaluation and actual stock GLTFLoader receipts."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=json.loads((D/'evaluation.json').read_text());s=json.loads((D/'stock-native-receipt.json').read_text());fit=json.loads((D/'fit-receipt.json').read_text())
 im=Image.open(D/'private/stock.png').convert('RGB');assert im.size==(1536,1152) and np.asarray(im).std()>10
 q={}
 for k in ('source','A','B'):
  p=s[k];h=r['source_GLB_SHA256']if k=='source' else r[k+'_GLB_SHA256'];assert p['sha']==h
  q[k]={'glb_sha256':h,'stock_max_cpu_error_mm':max(x for row in p['states']for x in row['stock_to_cpu_max_mm'].values()),'stock_shape_preview_weight_error':max(abs(w-v)for x in p['previewWeights'].values()for w,v in zip(x,[.65,.35])),'stock_return_weight_error':max(abs(w)for x in p['returnWeights'].values()for w in x),'native_joint_count':min(x['joints']for x in p['meshes'].values()),'native_morph_names_equal':all(x['morphs']=={'Chest_L':0,'Spine_L':1}for x in p['meshes'].values()),'native_triangles':[p['meshes']['body']['T'],p['meshes']['garment']['T']]}
 for k in ('A','B'):
  ss=r['summary'][k];g=ss.pop('gates_without_stock');g['G1_readback'] &= q[k]['stock_max_cpu_error_mm']<=.01 and q[k]['native_joint_count']==107 and q[k]['native_triangles']==[16732,3506]
  g['G7_morph_pose_stock_readback']=g.pop('G7_morph_pose_pending_stock') and q[k]['native_morph_names_equal'] and q[k]['stock_shape_preview_weight_error']<1e-6 and q[k]['stock_return_weight_error']==0
  ss['absolute_gates']=g;ss['absolute_pass']=sum(g.values());ss['absolute_total']=len(g)
 r['stock_pending']=False;r['stock_summary']=q;r['stock_image_sha256']=sha(D/'private/stock.png');r['stock_receipt_sha256']=sha(D/'stock-native-receipt.json');r['evaluation_sha256']=sha(D/'evaluation.json');r['prereg_sha256']=sha(D/'prereg.sha256');r['candidate_freeze_sha256']=sha(D/'candidate-freeze.sha256')
 r['visual_review']={'actual_board_inspected':True,'scope':'Source/A/B stock native diagnostic clothing visually closely matched on four fixed states; no new obvious aperture or drape discontinuity. Existing source navel crease and source geometry/skin artifacts on side unchanged visually; this is a fitted underlayer, not a garment design or production art acceptance. Source texture intentionally omitted.'}
 r['verdict']='SCOPED_PASS' if r['summary']['B']['absolute_pass']==7 and all(r['comparative']['gates'].values())else 'REJECT'
 (D/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
 # Label actual screenshot; do not alter panel pixels. Add measured summary header.
 o=Image.new('RGB',(1660,1278),(245,244,240));o.paste(im,(124,96));draw=ImageDraw.Draw(o)
 fonts=['/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf','/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf']
 f=ImageFont.truetype(fonts[0],17);fb=ImageFont.truetype(fonts[1],19);big=ImageFont.truetype(fonts[1],26)
 draw.text((12,9),'Q9/e6 Actual native fitted torso | source vs per-shape refit vs fixed bind',font=big,fill=(28,36,44))
 draw.text((14,46),f"7 absolute gates each | 15 held shape/pose states | B / A elapsed = {fit['B_total_elapsed_s']:.3f}s / {fit['A_total_elapsed_s']:.3f}s",font=f,fill=(40,53,62))
 for i,t in enumerate(['Neutral / front','Combined 1+1 / 45°','0.65+0.35 / bend / 90°','0.35+0.65 / side / 155°']):draw.text((135+384*i,73),t,font=fb,fill=(37,46,56))
 for j,t in enumerate(['SOURCE','A: REFIT','B: BIND']):draw.text((8,100+384*j),t,font=fb,fill=(44,54,64))
 draw.text((14,1252),'Actual standard GLTFLoader | original topology/UV/weights | diagnostic materials only, CC0 source; no original model distributed',font=f,fill=(40,53,62))
 o.save(D/'actual-comparison.jpg',quality=94,subsampling=0)
 print(r['verdict'],r['summary'],r['comparative'])
if __name__=='__main__':main()
