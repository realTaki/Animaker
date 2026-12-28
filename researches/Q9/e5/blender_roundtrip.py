"""Use exact upstream export_asset with documented 4.3 legacy action option."""
import bpy,json,sys,time,hashlib,struct,traceback
from pathlib import Path
argv=sys.argv[sys.argv.index('--')+1:];src,folder,upstream=map(Path,argv);folder=folder.resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x):(folder/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
assert bpy.app.version_string=='4.3.2'
assert sha(upstream/'export_asset.py')=='fd0445ed3078e02a82a59098ce5acc5acb046032995d2bf1679d5aa80cdb7226'
sys.path.insert(0,str(upstream));import export_asset as exp
raw=src.read_bytes();l=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+l]);meshes={n['name']for n in j['nodes']if 'mesh'in n}
bpy.ops.wm.read_factory_settings(use_empty=True);t=time.perf_counter();bpy.ops.import_scene.gltf(filepath=str(src));elapsed=time.perf_counter()-t
scene=bpy.context.scene
eligible=[o.name for o in scene.objects if o.type in ['MESH','ARMATURE','EMPTY'] and (o.type!='MESH' or o.name in meshes)]
scene_mesh={o.name for o in scene.objects if o.type=='MESH'};print('SCENE_MESHES',len(scene_mesh),scene_mesh-meshes,meshes-scene_mesh,flush=True)
actions=[{'name':a.name,'frames':list(a.frame_range),'fcurves':len(a.fcurves) if hasattr(a,'fcurves') else None}for a in bpy.data.actions]
rec={'runtime':bpy.app.version_string,'source':sha(src),'import_seconds':elapsed,'scene_meshes':sorted(scene_mesh),'native_meshes':sorted(meshes),'missing_source_meshes':sorted(meshes-scene_mesh),'scene_extra_meshes':sorted(scene_mesh-meshes),'non_scene_mesh_objects':sorted({o.name for o in bpy.data.objects if o.type=='MESH'}-scene_mesh),'export_scope':eligible,'armatures':[{'name':o.name,'bones':len(o.data.bones),'nla_tracks':[x.name for x in o.animation_data.nla_tracks] if o.animation_data else []}for o in scene.objects if o.type=='ARMATURE'],'actions':actions,'shape_key_names':{o.name:[x.name for x in o.data.shape_keys.key_blocks][1:]for o in scene.objects if o.type=='MESH' and o.data.shape_keys},'direct_upstream':{},'compat':{}}
save('import-receipt.json',rec)
t=time.perf_counter()
try:
 rec['direct_upstream']=exp.run(preset='gltf',objects=eligible,out=str(folder/'B0-upstream.glb'));rec['direct_upstream']['seconds']=time.perf_counter()-t
except Exception as e:
 rec['direct_upstream']={'error_type':type(e).__name__,'error':str(e),'seconds':time.perf_counter()-t,'file_exists':(folder/'B0-upstream.glb').exists()}
save('export-receipt.json',rec);print('DIRECT',rec['direct_upstream'],flush=True)
# This exact 4.3 flag is explicitly documented by upstream --set and avoids
# Action.slots branch. No other exporter option, geometry, source scope change.
t=time.perf_counter()
try:
 z=exp.run(preset='gltf',objects=eligible,out=str(folder/'B-compat.glb'),set=['export_anim_single_armature=false']);rec['compat']=z;rec['compat']['seconds']=time.perf_counter()-t
 if (folder/'B-compat.glb').exists():rec['compat']['sha256']=sha(folder/'B-compat.glb');rec['compat']['bytes']=(folder/'B-compat.glb').stat().st_size
except Exception as e:
 rec['compat']={'error_type':type(e).__name__,'error':str(e),'seconds':time.perf_counter()-t,'file_exists':(folder/'B-compat.glb').exists(),'trace_hint':traceback.format_exc().splitlines()[-5:]}
save('export-receipt.json',rec);print('COMPAT',rec['compat'],flush=True)
