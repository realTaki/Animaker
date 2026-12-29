"""Reporting only: consume frozen readback and actual stock screenshots, never fit or render."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
load=lambda p:json.loads((D/p).read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rep=load('native-repack-receipt.json')
cu=load('actual-cpu-pose-normal-receipt.json')
st=load('stock-native-receipt.json')
ident=load('exact-native-array-and-view-identity.json')
res={'scope':'exact sparse native glTF morph representation, two original user roles only','protocol_sha256':sha(D/'protocol-prefreeze.sha256'),'source_originals_immutable':True,'roles':{},'limitations':['No new morph shape, art or collision acceptance.','Pilot direct existing named controls, not a native facial animation; Willow original native expression clip midpoint and peak.','No approximate sparsification: all raw bits, even signed zeros if present, are preserved. Actual source contains no signed-zero components.','Ordinary renderer densifies morph attributes; measured typed array allocation unchanged, no GPU memory or speed improvement claim.','Unsupported schemas fail closed; prior actual r179 sparse capability does not establish arbitrary glTF reader support.','Timing sequential in one browser; descriptive, no causal speed gate.']}
for role in rep:
 r,c,s=rep[role],cu[role],st['roles'][role]
 a,b=s['arms']['A'],s['arms']['B']
 assert r['source_sha256']==c['original_sha256'] and r['B_sha256']==c['B_sha256']
 exact_raw=r['actual_all_original_accessor_raw_bit_exact']==len(ident[role]['all_raw_accessor_sha256'])
 exact_views=r['all_other_view_raw_bytes_exact']==len(ident[role]['preserved_view_raw_sha_and_index_map'])
 target_exact=r['all_original_morph_raw_bit_exact']==len(a['allMorphHashRows'])==len(b['allMorphHashRows']) and a['allMorphRawHashesMatch'] and b['allMorphRawHashesMatch']
 pair=s['paired'];n=c['held_native_state_count']
 maxab=max(x['maxPairedABMm'] for x in b['actualStates'])
 maxcpu=max(x['maxCPUReferenceMm'] for z in (a,b) for x in z['actualStates'])
 stockpass=maxab<=.00001 and maxcpu<=.05 and target_exact and a['actualClips']==b['actualClips'] and a['actualNativeMeshes']==b['actualNativeMeshes'] and len(a['actualStates'])==len(b['actualStates'])==n
 pixelpass=len(pair)==n*4 and all(x['A_sha']==x['B_sha'] and x['differentPixels']==x['differentChannels']==x['maxChannelDifference']==0 for x in pair)
 selected=100*r['actual_selected_payload_savings_bytes']/r['actual_selected_dense_bytes'];whole=100*(1-r['new_file_bytes']/r['old_file_bytes'])
 gates={'G1_schema_and_custody':exact_raw and exact_views and r['source_unchanged_metadata_and_semantics_exact'] and r['all_source_image_view_bytes_exact']==len(ident[role]['actual_unchanged_image_raw_sha256']),
 'G2_all_original_target_bits':target_exact,'G3_actual_CPU_P_I_N_parity':c['all_pose_P_I_exact'] and c['all_independent_pose_N_exact'] and c['max_actual_pose_P_mm']==c['max_pose_N_error']==0,
 'G4_actual_stock_native_target_pose':stockpass,'G5_actual_paired_pixel_fidelity':pixelpass,'G6_actual_compact_storage':selected>=50 and whole>0}
 res['roles'][role]={'gates':gates,'passed':sum(gates.values()),'total':len(gates),'source_sha256':r['source_sha256'],'candidate_sha256':r['B_sha256'],
 'eligible_morph_attrs':r['eligible_source_target_attrs'],'actual_allzero_attrs':r['eligible_implicit_zero_accessors'],'selected_payload_bytes':[r['actual_selected_dense_bytes'],r['actual_selected_sparse_payload_plus_index_align']],'selected_saving_percent':selected,'full_file_bytes':[r['old_file_bytes'],r['new_file_bytes']],'full_file_saving_percent':whole,
 'all_original_accessor_raw_bit_exact':r['actual_all_original_accessor_raw_bit_exact'],'all_original_morph_raw_bit_exact':r['all_original_morph_raw_bit_exact'],'all_other_source_view_raw_exact':r['all_other_view_raw_bytes_exact'],'source_images_exact':r['all_source_image_view_bytes_exact'],
 'native_state_count':n,'cpu_actual_all_native_posed_rows':c['total_actual_posed_vertex_rows'],'CPU_max_P_mm':c['max_actual_pose_P_mm'],'CPU_max_N_abs_error':c['max_pose_N_error'],'stock_actual_native_read_rows_per_arm':sum(x['nativeRows'] for x in b['actualStates']),'stock_max_A_B_P_mm':maxab,'stock_max_own_CPU_P_mm':maxcpu,'actual_pixel_pairs':len(pair),'actual_pairs_with_different_pixels':sum(x['differentPixels']>0 for x in pair),'stock_decoded_typed_morph_bytes':[a['decodedTypedMorphBytes'],b['decodedTypedMorphBytes']],
 'repack_s':r['actual_repack_s'],'CPU_evaluate_s':c['elapsed_s'],'stock_single_sequential_parse_ms':[a['parseMs'],b['parseMs']],'stock_actual_stage_ms':[a['actualTotalStageMs'],b['actualTotalStageMs']]}
assert all(x['passed']==6 for x in res['roles'].values())
res['verdict']='6/6 per source PASS in exact native representation scope'
(D/'RESULT.json').write_text(json.dumps(res,indent=2)+'\n')
# All panels are actual original and candidate native screenshots (selected frozen rows).
fpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=lambda n:ImageFont.truetype(fpath,n) if Path(fpath).is_file() else ImageFont.load_default(size=n)
b=Image.new('RGB',(1312,1530),'#edf1f5');d=ImageDraw.Draw(b)
d.text((16,14),'Q9/e41  |  Exact sparse native morph storage',font=font(27),fill='#182431')
d.text((16,51),'Original A  /  compact B   |   92/92 actual ordinary + normal pixel pairs exact',font=font(18),fill='#36475a')
cols=[('A','ordinary'),('B','ordinary'),('A','normal'),('B','normal')]
for ci,(arm,mode) in enumerate(cols): d.text((18+ci*324,84),('Original' if arm=='A' else 'Compact')+' '+arm+' / '+('color' if mode=='ordinary' else 'normal debug'),font=font(18),fill='#1e334a')
for ri,(role,state) in enumerate([('Pilot','Lips 1'),('Pilot','Blink 2/3 + lips'),('Willow','Joyful smile peak'),('Willow','Natural blink peak')]):
 y=140+ri*346
 d.text((16,y-24),role+' - '+state,font=font(15),fill='#36475a')
 for ci,(arm,mode) in enumerate(cols):
  m=next(x for x in st['boards'] if (x['role'],x['state'],x['arm'],x['mode'])==(role,state,arm,mode))
  p=D/'private-stock-panels'/m['file'];assert sha(p)==m['raw_sha256'];im=Image.open(p).convert('RGB');assert im.size==(320,320);b.paste(im,(8+ci*324,y))
b.save(D/'actual-stock-board.jpg',quality=94,subsampling=0)
print(json.dumps(res,indent=2))
