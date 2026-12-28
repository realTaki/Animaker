"""Actual clean Blender re-import. The upstream checker lacks legacy Action APIs.
Preflight hash iteration avoids *known import infrastructure bug* before any input.
"""
import bpy,sys,time,json,hashlib,os
from pathlib import Path
folder,upstream=map(Path,sys.argv[sys.argv.index('--')+1:])
order=set();order.update(set(['__SKINTONEUNCOVERED','__DRAWING']))
print('CUSTOM_ATTRIBUTE_ORDER',list(order),flush=True)
if list(order)!=['__SKINTONEUNCOVERED','__DRAWING']:
 print('PREIMPORT_INCOMPATIBLE_HASH_ORDER',flush=True);sys.exit(4)
assert hashlib.sha256((upstream/'check_export.py').read_bytes()).hexdigest()=='d9f31444456f5092e908d7624ca09e52ed984ac481ed2a64636018e14dc2fed8'
sys.path.insert(0,str(upstream));import check_export as c
legacy=lambda a:len(a.fcurves)>0
def resources_43():
 # Same resource fields and criteria, replacing only v5 action traversal with
 # legacy 4.3 Action.fcurves API. No changes to upstream source on disk.
 images=[im for im in bpy.data.images if im.source=='FILE']
 missing=[im.name for im in images if not im.packed_file and not os.path.isfile(bpy.path.abspath(im.filepath,library=im.library))]
 actions=[a for a in bpy.data.actions if legacy(a)]
 clips=sorted(actions,key=lambda a:a.name)[:30];r=bpy.context.scene.render
 return {'images':len(images),'missing_images':missing[:20],'armatures':len(bpy.data.armatures),'bones':sum(len(a.bones)for a in bpy.data.armatures),'actions':len(actions),'clips':[a.name for a in clips],'clip_ranges':{a.name:list(a.frame_range)for a in clips},'fps':round(r.fps/r.fps_base,6)}
req=['materials','textures','skin','morphs','animation']
result={'runtime':bpy.app.version_string,'embedded_hash_order':list(order),'requirements':req,'scope':'presence checks only, independent direct glTF fidelity checks separate'}
for fn in ['A-native.glb','B-compat.glb']:
 result[fn]={};t=time.perf_counter();orig=c._resources
 try:result[fn]['pristine']=c.run(file=str(folder/fn),require=req,frame=0)
 except Exception as e:result[fn]['pristine']={'error_type':type(e).__name__,'error':str(e)}
 result[fn]['pristine']['seconds']=time.perf_counter()-t
 c._resources=resources_43;t=time.perf_counter()
 try:result[fn]['compat']=c.run(file=str(folder/fn),require=req,frame=0)
 except Exception as e:result[fn]['compat']={'error_type':type(e).__name__,'error':str(e)}
 result[fn]['compat']['seconds']=time.perf_counter()-t;c._resources=orig
 print(fn,result[fn]['pristine'],result[fn]['compat'],flush=True)
(folder/'blender-reimport-receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
