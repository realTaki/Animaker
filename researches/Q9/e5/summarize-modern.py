"""Source-free summary of actual supported-version run using unchanged gates."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from verify_native import GLB,save,sha
p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();D=a.folder
def read(fn):return json.loads((D/fn).read_text())
f=read('native-fidelity.json');r=read('resource-fidelity.json');e=read('modern-export-receipt.json');b=read('modern-check-receipt.json');m=read('mixer-independent-comparison.json');c=read('actual-cpu-render-receipt.json')
A,B=GLB(D/'A-native.glb'),GLB(D/'B-modern.glb');x,y=f['native'],f['exported'];rows=f['mesh_diagnostics'];keys=list(x['clips'])
def scale(g,k,t):
 i=next(i for i,n in enumerate(g.nodes)if n.get('name')=='Head');w,_=g.matrices(k,t)
 return {'local_static_scale':g.nodes[i].get('scale',[1.,1.,1.]),'world_column_scales':np.linalg.norm(w[i][:3,:3],axis=0).tolist(),'world_position':w[i][:3,3].tolist()}
bindings={k:{'A_channels':x['clips'][k]['channels'],'B_channels':y['clips'][k]['channels'],'missing_source_bindings':sorted(set(x['clips'][k]['bindings'])-set(y['clips'][k]['bindings'])),'added_count':len(set(y['clips'][k]['bindings'])-set(x['clips'][k]['bindings'])),'duration_delta_seconds':y['clips'][k]['seconds']-x['clips'][k]['seconds']}for k in keys}
clips={k:{'source_seconds':v['duration_A_s'],'export_seconds':v['duration_B_s'],'max_tracked_mm':max(u['max_tracked_mm']for u in v['samples']),'max_part_rms_mm':max(u['max_part_rms_mm']for u in v['samples']),'postfreeze_nearest_max_mm':max(u['max_mm']for u in r['nearest_diagnostic'][k])}for k,v in f['clip_diagnostics'].items()if v['export_clip'] and v['samples']}
check={k:{'pass':v.get('pass'),'error':v.get('error'),'mesh_count':v.get('imported',{}).get('meshes'),'triangles':v.get('imported',{}).get('tris'),'morphs':v.get('imported',{}).get('morphs'),'actions':v.get('imported',{}).get('actions'),'armature_bones':v.get('imported',{}).get('bones'),'dimensions_m':v.get('imported',{}).get('dimensions_m'),'seconds':v['seconds']}for k,v in b.items()if k.endswith('.glb')}
material_diffs={}
for part,t in r['parts'].items():
 vals=[]
 for u,v in zip(t['A_materials'],t['B_materials']):
  for k in u:
   if k=='name':continue
   if k in ['baseColorFactor','metallicFactor','roughnessFactor','alphaCutoff']:
    d=float(np.max(np.abs(np.asarray(u[k])-np.asarray(v[k]))))
    if d>1e-6:vals.append([k,d])
   elif u[k]!=v[k]:vals.append([k,u[k],v[k]])
 if len(t['A_materials'])!=len(t['B_materials']):vals.append(['primitive-material-count'])
 if vals:material_diffs[part]=vals
out={'experiment':'Q9/e5 — 5.2.6 supported pristine repeat','verdict':'REJECT' if not all(f['gates'].values()) or r['same_encoded_image_multiset'] is False else 'REVIEW_RESOURCE_GATE','runtime':'Blender 5.2.6 LTS build7ff2de0bb2c1','official_archive_sha256':'cb46b4a3f2cb033e4a1813d024ca5b184bd8738194e5aca8e6d313cd8a4cde4e','official_binary_sha256':'c5907a884f93fb077567b5fc68e6cc62d9fdc5f9e44641331c033ec17e986f17','installed_bytes':1237819351,'source_protocol_sha256':sha(D/'protocol-modern.md'),'pristine_export_success':e['direct_upstream']['ok'],'compat_override':e['compat_override'],'import_seconds':e['import_seconds'],'export_seconds':e['direct_upstream']['seconds'],'A_sha256':x['sha256'],'B_sha256':y['sha256'],'A_bytes':x['bytes'],'B_bytes':y['bytes'],'A_counts':{k:x[k]for k in ['nodes','mesh_nodes','meshes','skins','materials','images','textures','animations','triangles']},'B_counts':{k:y[k]for k in ['nodes','mesh_nodes','meshes','skins','materials','images','textures','animations','triangles']},'A_vertices':sum(v['A_vertices']for v in rows.values()),'B_vertices':sum(v['B_vertices']for v in rows.values()),'A_mapped_within_0p1mm':sum(v['neutral_A_to_B_mapping']['mapped']for v in rows.values()),'B_mapped_within_0p1mm':sum(v['neutral_B_to_A_mapping']['mapped']for v in rows.values()),'zero_neutral_correspondence_mesh_names':[k for k,v in rows.items()if v['neutral_A_to_B_mapping']['mapped']==v['neutral_B_to_A_mapping']['mapped']==0],'clip_name_count_same':set(keys)==set(y['clips']),'exact_channel_binding_sets_count':sum(x['clips'][k]['bindings']==y['clips'][k]['bindings']for k in keys),'maximum_duration_delta_seconds':max(abs(v['duration_delta_seconds'])for v in bindings.values()),'clip_binding_diagnostics':bindings,'clip_pose_diagnostics':clips,'neutral_rest_surface_diagnostic':r['nearest_diagnostic']['rest'][0],'head_scale_rest':{'A':scale(A,None,0),'B':scale(B,None,0)},'head_scale_at_idle_midtime':{'A':scale(A,'Idle_Look',1.9),'B':scale(B,'Idle_Look',1.9)},'image_encoded_and_decoded_payloads_equal':r['same_encoded_image_multiset'] and r['same_decoded_rgba_multiset'],'material_parameter_differences_gt_1e_6_or_nonnumeric':material_diffs,'missing_attribute_names':{k:v['missing_source_attribute_names']for k,v in r['parts'].items()if v['missing_source_attribute_names']},'strict_gates':f['gates'],'resource_and_channel_fidelity_gate':False,'blender_pristine_presence_checker':check,'mixer_independent_sample_count':m['point_count'],'mixer_direct_max_mm':m['max_mm'],'mixer_direct_rms_mm':m['rms_mm'],'actual_cpu_render_count':len(c['rows']),'actual_cpu_render_scope':c['renderer'],'board_hashes':{k:sha(D/k)for k in ['actual-roundtrip-color.jpg','actual-roundtrip-clay.jpg']},'raw_receipt_hashes':{k:sha(D/k)for k in ['modern-export-receipt.json','modern-check-receipt.json','native-fidelity.json','resource-fidelity.json','mixer-independent-comparison.json','actual-cpu-render-receipt.json']}}
save(a.out,out)
