import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=sys.argv[-1],merge_vertices=False)
print('ACTUAL_NAMES',[(o.name,o.type,o.parent.name if o.parent else None) for o in bpy.context.scene.objects if o.name.startswith(('Torso','Coat'))]);
for o in [bpy.data.objects['Pilot']]+[v for v in bpy.context.scene.objects if v.type=='MESH' and v.data.shape_keys and 'Elbow_L_volume_corrective' in v.data.shape_keys.key_blocks]:
 d=o.animation_data if o.type=='ARMATURE' else o.data.shape_keys.animation_data
 print('NATIVE',o.name,'key',list(o.data.shape_keys.key_blocks.keys()) if o.type=='MESH' else None,'active',d.action.name if d.action else None,'action slots',[(t.name,t.mute,[(s.action.name,s.action_slot.identifier if s.action_slot else None) for s in t.strips]) for t in d.nla_tracks])
print('NATIVE ACTIONS',[(a.name,[(s.identifier,s.target_id_type) for s in a.slots]) for a in bpy.data.actions if a.name.startswith(('Sprint','Walk','Trot','Jog','Guard','Shot'))])
