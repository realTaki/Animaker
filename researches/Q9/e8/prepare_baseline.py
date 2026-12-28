"""Import the one actual original role and freeze its local Blender working copy."""
import bpy,sys,json,hashlib,time
from pathlib import Path
src,folder=map(Path,sys.argv[sys.argv.index('--')+1:]);s=hashlib.sha256(src.read_bytes()).hexdigest()
assert s=='e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775';assert bpy.app.version[:3]==(5,2,6)
bpy.ops.wm.read_factory_settings(use_empty=True)
t=time.perf_counter();bpy.ops.import_scene.gltf(filepath=str(src));elapsed=time.perf_counter()-t
mesh=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.name!='Icosphere'];arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE');assert len(mesh)==34 and len(arm.data.bones)==158 and len(bpy.data.actions)==29
morph={o.name:[k.name for k in o.data.shape_keys.key_blocks][1:]for o in mesh if o.data.shape_keys}
assert sum(map(len,morph.values()))==43
face=[n for n,k in morph.items() if 'Lips_part'in k];assert len(face)==1
assert all('Blink'in morph[n] for n in ['Upper_eyelid_skin','Upper_eyelid_skin_1'])
h=arm.pose.bones['Head'];assert all(abs(v-1.12)<1e-6 for v in h.scale)
bpy.context.preferences.filepaths.save_version=0
t=time.perf_counter();out=folder/'baseline.blend';bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)
r={'runtime':bpy.app.version_string,'source_sha256':s,'baseline_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'baseline_bytes':out.stat().st_size,'actual_scene_mesh_names':sorted(o.name for o in mesh),'helper_scene_meshes':sorted(o.name for o in bpy.context.scene.objects if o.type=='MESH' and o not in mesh),'armature':arm.name,'bones':len(arm.data.bones),'actions':sorted(a.name for a in bpy.data.actions),'native_morph_names':morph,'head_pose_scale':list(h.scale),'face_with_lips_key':face[0],'import_wall_seconds':elapsed,'save_wall_seconds':time.perf_counter()-t}
(folder/'baseline-receipt.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
print('BASELINE',r,flush=True)
