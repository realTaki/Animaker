"""Post-freeze import-side diagnosis of already frozen actual binaries, no export."""
import bpy,sys,json
from pathlib import Path
import numpy as np
root=Path(sys.argv[sys.argv.index('--')+1]);out={}
def cols(m):return np.linalg.norm(np.asarray(m)[:3,:3],axis=0).tolist()
for fn in ['A-native.glb','B-modern.glb']:
 bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str((root/fn).resolve()))
 arm=next(x for x in bpy.context.scene.objects if x.type=='ARMATURE' and x.name=='Pilot');bone=arm.data.bones['Head'];pose=arm.pose.bones['Head']
 z=[]
 def state(label):
  bpy.context.view_layer.update();x={'label':label,'frame':bpy.context.scene.frame_current,'frame_sub':bpy.context.scene.frame_subframe,'pose_position':arm.data.pose_position,'bone_pose_scale':list(pose.scale),'bone_basis_scale':cols(pose.matrix_basis),'bone_pose_matrix_scale':cols(pose.matrix),'bone_world_matrix_scale':cols(arm.matrix_world@pose.matrix),'bone_rest_matrix_scale':cols(bone.matrix_local),'active_action':arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None,'unmuted_nla_tracks':[a.name for a in arm.animation_data.nla_tracks if not a.mute]}
  obj=bpy.context.scene.objects.get('Fixed_globe_and_lids')
  if obj:x['fixed_globe_world_matrix_scale']=cols(obj.matrix_world)
  z.append(x)
 state('immediately after glTF import')
 for frame in [0,1]:
  bpy.context.scene.frame_set(frame);state('frame '+str(frame))
 out[fn]=z
(root/'head-import-diagnostic.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
