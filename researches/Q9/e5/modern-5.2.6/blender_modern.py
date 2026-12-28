"""Same actual source, same pristine pinned upstream export/check, Blender 5.2.6."""
import bpy,sys,time,hashlib,json,struct,traceback
from pathlib import Path
source,folder,up=map(Path,sys.argv[sys.argv.index('--')+1:]);folder=folder.resolve();source=source.resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,z):(folder/p).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
assert bpy.app.version[:3]==(5,2,6)
assert sha(source)=='30beed07708a2f271dc02bf69ab32097ef05043a8b246bb843a8887b5f033e48'
assert sha(up/'export_asset.py')=='fd0445ed3078e02a82a59098ce5acc5acb046032995d2bf1679d5aa80cdb7226'
assert sha(up/'check_export.py')=='d9f31444456f5092e908d7624ca09e52ed984ac481ed2a64636018e14dc2fed8'
sys.path.insert(0,str(up));import export_asset as exp
raw=source.read_bytes();l=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+l]);names={n['name']for n in j['nodes']if 'mesh'in n}
receipt={'runtime':bpy.app.version_string,'source_sha256':sha(source),'version_hash':bpy.app.build_hash.decode(),'compat_override':False}
t=time.perf_counter();bpy.ops.wm.read_factory_settings(use_empty=True)
try:bpy.ops.import_scene.gltf(filepath=str(source));receipt['import_seconds']=time.perf_counter()-t
except Exception as e:
 receipt['import_error']={'type':type(e).__name__,'message':str(e),'seconds':time.perf_counter()-t};save('modern-export-receipt.json',receipt);raise
scene=bpy.context.scene
eligible=[o.name for o in scene.objects if o.type in ['MESH','ARMATURE','EMPTY'] and (o.type!='MESH' or o.name in names)]
mesh={o.name for o in scene.objects if o.type=='MESH'}
receipt.update({'scene_meshes':sorted(mesh),'missing_source_meshes':sorted(names-mesh),'extra_scene_meshes':sorted(mesh-names),'export_scope':eligible,'armatures':[{'name':o.name,'bones':len(o.data.bones)}for o in scene.objects if o.type=='ARMATURE'],'imported_actions':len(bpy.data.actions)})
print('IMPORT',receipt,flush=True);save('modern-export-receipt.json',receipt)
t=time.perf_counter()
try:
 v=exp.run(preset='gltf',objects=eligible,out=str(folder/'B-modern.glb'));v['seconds']=time.perf_counter()-t
 if (folder/'B-modern.glb').exists():v.update(sha256=sha(folder/'B-modern.glb'),bytes=(folder/'B-modern.glb').stat().st_size)
 receipt['direct_upstream']=v
except Exception as e:receipt['direct_upstream']={'error_type':type(e).__name__,'error':str(e),'seconds':time.perf_counter()-t,'trace':traceback.format_exc().splitlines()[-6:]}
save('modern-export-receipt.json',receipt);print('MODERN_EXPORT',receipt['direct_upstream'],flush=True)
