"""Report sealed diagnostic results, maintain original qualification FAIL."""
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((D/'evaluation-d.json').read_text());s=json.loads((D/'stock-native-receipt.json').read_text());f=json.loads((D/'generate-d-receipt.json').read_text());pre=json.loads((D/'physical-feasibility.json').read_text());anchor=json.loads((D/'actual-anchor-guard.json').read_text());invariant=json.loads((D/'native-invariant-d.json').read_text())
assert not pre['qualified']and pre['amplitude_mm']==.03 and pre['gates']['body_anchor_gap']==False
im=Image.open(D/'private/stock.png').convert('RGB');assert im.size==(1536,1152) and np.asarray(im).std()>10
q={}
for k,p in s.items():
 assert p['sha']==r['native_glbs'][k]
 q[k]={'sha256':p['sha'],'stock_max_CPU_error_mm':max(z for x in p['states']for z in x['stock_to_cpu_max_mm'].values()),'shape_preview_weight_error':max(abs(w-v)for x in p['previewWeights'].values()for w,v in zip(x,[.65,.35])),'return_weight_error':max(abs(w)for x in p['returnWeights'].values()for w in x),'morph_names_exact':all(x['morphs']=={'Chest_L':0,'Spine_L':1}for x in p['meshes'].values()),'actual_triangles':[p['meshes']['body']['T'],p['meshes']['garment']['T']],'joints':min(x['joints']for x in p['meshes'].values())}
for scope in r['summary']:
 for k in ('C','D'):
  ss=r['summary'][scope][k];g=ss.pop('gates_without_stock');u=q[k];g['G1_readback'] &= u['stock_max_CPU_error_mm']<=.01 and u['actual_triangles']==[16732,3506] and u['joints']==107
  g['G7_morph_pose_stock']=g.pop('G7_morph_pose_pending_stock') and u['shape_preview_weight_error']<1e-6 and u['return_weight_error']==0 and u['morph_names_exact']
  ss['absolute_gates']=g;ss['pass_count']=sum(g.values());ss['gate_count']=len(g)
 r0=[x for x in r['states']if x[scope]]
 for k in ('source','C','D'):
  a=[x for x in r0 if x['weights'][1]>0]; b=[x for x in r0 if x['weights'][1]==0]
  p={'active_state_count':len(a),'active_target_cross_states':sum(x[k]['target_pair']for x in a),'active_alternate_cross_states':sum(x[k]['alternate_pair']for x in a),'inactive_target_cross_states':sum(x[k]['target_pair']for x in b)}
  if k!='source':p['active_min_dynamic_gap_mm']=min(x[k]['target_dynamic_gap_mm']for x in a)
  r['summary'][scope].setdefault('target_pair',{})[k]=p
r['stock_pending']=False;r['stock']=q;r['stock_receipt_sha256']=sha(D/'stock-native-receipt.json');r['stock_image_sha256']=sha(D/'private/stock.png');r['evaluation_sha256']=sha(D/'evaluation-d.json');r['D_candidate_freeze_sha256']=sha(D/'candidate-freeze.sha256');r['D_diagnostic_prereg_sha256']=sha(D/'diagnostic-prereg.sha256');r['D_original_STOP_sha256']=sha(D/'preflight-STOP.sha256')
r['original_qualification']={'verdict':'STOP_FAIL_UNCHANGED','gates':pre['gates'],'body_anchor_min_mm':pre['body_anchor_gap_min_mm'],'original_source_has_alternate_8_of_8':True,'source_relative_new_alternate_old_states':0}
r['actual_exported_anchor_guard']=anchor['summary'];r['actual_native_invariant']=invariant;r['D_generation_elapsed_s']=f['elapsed_s'];r['D_amplitude_mm']=f['fixed_amplitude_mm']
a=np.asarray(im,dtype=np.int16);x=a[384:768];y=a[768:1152];d=np.abs(x-y);r['stock_C_D_pixel_diagnostic']={'mean_abs_RGB_255':float(d.mean()),'changed_pixel_count':int((d.max(2)>0).sum()),'max_channel_difference':int(d.max()),'over_5_RGB_pixel_count':int((d.max(2)>5).sum()),'all_pixels':int(d.shape[0]*d.shape[1])}
r['visual_review']={'actual_native_stock_inspected':True,'scope':'Actual source/C/D fresh four native views: C/D essentially indistinguishable at ordinary render scale, source navel structure unchanged; exact near-tangent contact assessed by numeric gate, no art improvement claim.'}
r['diagnostic_source_relative_verdict']='SCOPED_DIAGNOSTIC_PASS'if all(r['summary'][scope]['D']['pass_count']==7 for scope in r['summary'])else 'DIAGNOSTIC_REJECT'
r['promotion']='NONE — original pre-export qualification failed and remains unchanged; diagnostic only'
(D/'result-d.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
o=Image.new('RGB',(1660,1278),(245,244,240));o.paste(im,(124,96));dr=ImageDraw.Draw(o);reg='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf';f0=ImageFont.truetype(reg,17);f1=ImageFont.truetype(bold,19);big=ImageFont.truetype(bold,26)
dr.text((12,9),'Q9/e6 D: actual native diagnostic after original qualification STOP',font=big,fill=(28,36,44))
dr.text((14,46),'Original preflight FAIL preserved; fixed .030 mm local separation; no production acceptance',font=f0,fill=(40,53,62))
for i,t in enumerate(['.15+.45 / front',' .55+.9 / 45°','.9+.25 / 0.75 bend / 90°','.9+.25 / 0.75 side / 155°']):dr.text((135+384*i,73),t,font=f1,fill=(37,46,56))
for j,t in enumerate(['SOURCE','C: LOCAL','D: DIAG']):dr.text((8,100+384*j),t,font=f1,fill=(44,54,64))
dr.text((14,1252),'Actual standard native glTF owner materials / new held shape interpolations and native controlled poses, not captured motion.',font=f0,fill=(40,53,62))
o.save(D/'actual-comparison-d.jpg',quality=94,subsampling=0)
print(r['original_qualification']['verdict'],r['diagnostic_source_relative_verdict']);print(json.dumps(r['summary'],indent=2))
