"""Exact shared actual Blender character edit operation, independent of transport."""
import bpy
import numpy as np
import hashlib,time,json
from pathlib import Path
def sha_array(a):
 a=np.ascontiguousarray(a);return hashlib.sha256(a.tobytes()).hexdigest()
def coords(block):
 x=np.empty((len(block.data),3),np.float32);block.data.foreach_get('co',x.ravel());return x
def find_face():
 hits=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.data.shape_keys and 'Lips_part' in o.data.shape_keys.key_blocks]
 assert len(hits)==1,[o.name for o in hits];return hits[0]
def scale_delta(o,key,factor):
 k=o.data.shape_keys.key_blocks;target=k[key];base=coords(k[0]);old=coords(target)
 new=base+np.float32(factor)*(old-base)
 target.data.foreach_set('co',new.ravel());o.data.update()
 actual=coords(target);assert np.array_equal(new,actual)
 return {'object':o.name,'key':key,'factor':factor,'vertex_count':len(old),'changed_vertices':int(np.any(old!=actual,axis=1).sum()),'before_delta_rms_m':float(np.sqrt(np.mean(np.sum((old.astype(float)-base)**2,axis=1)))),'after_delta_rms_m':float(np.sqrt(np.mean(np.sum((actual.astype(float)-base)**2,axis=1)))),'basis_sha256':sha_array(base),'before_sha256':sha_array(old),'after_sha256':sha_array(actual)}
def perform(stage):
 t=time.perf_counter()
 if stage==0:rows=[scale_delta(find_face(),'Lips_part',.90)]
 elif stage==1:rows=[scale_delta(bpy.context.scene.objects[n],'Blink',.95) for n in ['Upper_eyelid_skin','Upper_eyelid_skin_1']]
 elif stage==2:
  arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE' and o.name=='Pilot')
  b=arm.pose.bones['Head'];before=[float(v)for v in b.scale];assert np.allclose(before,[1.12]*3,atol=1e-6)
  b.scale=(1.10,1.10,1.10);rows=[{'object':arm.name,'bone':'Head','before_scale':before,'after_scale':list(b.scale)}]
 elif stage==3:rows=[scale_delta(bpy.context.scene.objects[n],'Blink',.95) for n in ['Lower_eyelid_skin','Lower_eyelid_skin_1']]
 elif stage==4:rows=[scale_delta(bpy.context.scene.objects[n],'Blink',.98) for n in ['Physical_tapered_upper_lash','Physical_tapered_upper_lash_1']]
 elif stage==5:rows=[scale_delta(bpy.context.scene.objects[n],'Blink',.98) for n in ['Lower_waterline','Lower_waterline_1']]
 else:raise ValueError(stage)
 bpy.context.view_layer.update()
 if stage==2:assert np.allclose(b.scale,[1.10]*3,atol=1e-6)
 return {'stage':stage,'operation_seconds':time.perf_counter()-t,'changes':rows}
def save_result(path):
 t=time.perf_counter();bpy.context.preferences.filepaths.save_version=0
 bpy.ops.wm.save_as_mainfile(filepath=str(Path(path).resolve()),compress=False)
 return {'save_seconds':time.perf_counter()-t,'file_bytes':Path(path).stat().st_size}
