import bpy,sys,json
from pathlib import Path
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1],merge_vertices=False)
s=bpy.context.scene
print('SCENE FPS',s.render.fps,s.render.fps_base,s.frame_start,s.frame_end)
for o in s.objects:
 if o.type in ('ARMATURE','MESH') and (o.type=='ARMATURE' or o.name in ['Torso','Coat']):
  d=o.animation_data
  print('OBJ',o.name,o.type,'verts/bones',len(o.data.vertices) if o.type=='MESH' else len(o.data.bones),'matrix world',list(map(list,o.matrix_world)), 'keys',list(o.data.shape_keys.key_blocks.keys()) if o.type=='MESH' and o.data.shape_keys else None,'act',d.action.name if d and d.action else None)
  print('NLA',[(t.name,t.mute,[(st.name,st.action.name if st.action else None,st.frame_start,st.frame_end,st.action_frame_start,st.action_frame_end,st.action_slot.identifier if st.action_slot else None)for st in t.strips]) for t in d.nla_tracks] if d else [])
print('ACTIONS',[(a.name,a.frame_range[:],[(z.identifier,z.target_id_type) for z in a.slots]) for a in bpy.data.actions][:40])
