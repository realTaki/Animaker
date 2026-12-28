"""Semantic digest of real Blender role data, and actual evaluated world geometry.
Hashes deterministic arrays by object identity, not .blend serialization bytes."""
import bpy,numpy as np,hashlib,json
from pathlib import Path
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def hash_array(x):
 a=np.ascontiguousarray(x);return hash_bytes(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
def json_digest(x):return hash_bytes(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def seq(data,prop,n,dtype):
 a=np.empty(len(data)*n,dtype);data.foreach_get(prop,a);return a.reshape(len(data),n)
def xyz(block):return seq(block.data,'co',3,np.float32)
def number(v):
 if isinstance(v,(str,bool,int,float)):return v
 try:return [float(x)for x in v]
 except (TypeError,ValueError):return str(v)
def matrix(M):return np.asarray(M,dtype=np.float32).tolist()
def attr_hash(a):
 if not len(a.data):return {'domain':a.domain,'type':a.data_type,'empty':True}
 x=a.data[0];out={'domain':a.domain,'type':a.data_type}
 for p in ['value','vector','color','quaternion','matrix']:
  if hasattr(x,p):
   v=getattr(x,p)
   if isinstance(v,str):out[p]=json_digest([getattr(q,p)for q in a.data]);return out
   if isinstance(v,bool):n=1;dtype=np.bool_
   elif isinstance(v,int):n=1;dtype=np.int32
   elif isinstance(v,float):n=1;dtype=np.float32
   else:
    vv=np.asarray(v);n=vv.size;dtype=np.float32
   try:out[p]=hash_array(seq(a.data,p,n,dtype)); return out
   except (TypeError,RuntimeError,ValueError):out[p]=json_digest([number(getattr(q,p))for q in a.data]);return out
 raise ValueError('Unknown attribute property '+a.name+' '+a.data_type)
def key_state(o):
 d=o.data.shape_keys
 if not d:return {}
 return {k.name:{'points':hash_array(xyz(k)),'relative_key':k.relative_key.name if k.relative_key else None,'value':float(k.value),'slider_min':float(k.slider_min),'slider_max':float(k.slider_max),'mute':bool(k.mute),'vertex_group':k.vertex_group}for k in d.key_blocks}
def mesh_state(o):
 m=o.data
 loops=seq(m.loops,'vertex_index',1,np.int32)
 poly=np.c_[seq(m.polygons,'loop_start',1,np.int32),seq(m.polygons,'loop_total',1,np.int32),seq(m.polygons,'material_index',1,np.int32),seq(m.polygons,'use_smooth',1,np.bool_)]
 wt=[];wts=[];g=[(g.name,g.lock_weight)for g in o.vertex_groups]
 for v in m.vertices:
  for h in sorted(v.groups,key=lambda a:a.group):wt.append((v.index,h.group));wts.append(h.weight)
 out={'vertices':len(m.vertices),'faces':len(m.polygons),'position':hash_array(seq(m.vertices,'co',3,np.float32)),'index':hash_array(loops),'polygon':hash_array(poly),'edges':hash_array(seq(m.edges,'vertices',2,np.int32)),'uv':{u.name:hash_array(seq(u.uv,'vector',2,np.float32))for u in m.uv_layers},'attrs':{a.name:attr_hash(a)for a in m.attributes},'skin_group_names':g,'skin_indices':hash_array(np.asarray(wt,np.int32).reshape(-1,2)),'skin_weights':hash_array(np.asarray(wts,np.float32)),'keys':key_state(o),'material_slots':[x.material.name if x.material else None for x in o.material_slots],'matrix_basis':matrix(o.matrix_basis),'parent':o.parent.name if o.parent else None}
 # Actual authored/evaluated corner normal digest on original static mesh.
 out['corner_normals']=hash_array(seq(m.corner_normals,'vector',3,np.float32))
 return out
def action_state(a):
 layers=[]
 for l in a.layers:
  strips=[]
  for s in l.strips:
   bags=[]
   for b in s.channelbags:
    curves=[]
    for f in b.fcurves:
     ks=f.keyframe_points
     curves.append({'path':f.data_path,'index':f.array_index,'extrap':f.extrapolation,'co':hash_array(seq(ks,'co',2,np.float32)),'left':hash_array(seq(ks,'handle_left',2,np.float32)),'right':hash_array(seq(ks,'handle_right',2,np.float32)),'interp':[i.interpolation for i in ks]})
    bags.append({'slot_handle':b.slot_handle,'curves':sorted(curves,key=lambda c:(c['path'],c['index']))})
   strips.append({'type':s.type,'bags':bags})
  layers.append({'name':l.name,'strips':strips})
 return {'slots':[(s.identifier,s.target_id_type,s.handle)for s in a.slots],'range':[float(x)for x in a.frame_range],'layers':layers}
def material_state(m):
 out={'diffuse_color':list(m.diffuse_color),'metallic':float(m.metallic),'roughness':float(m.roughness),'nodes':None}
 if m.use_nodes and m.node_tree:
  out['nodes']={'nodes':{n.name:{'type':n.bl_idname,'inputs':[(i.identifier,number(i.default_value)) for i in n.inputs if hasattr(i,'default_value')],'image':n.image.name if hasattr(n,'image')and n.image else None,'uv_map':n.uv_map if hasattr(n,'uv_map')else None}for n in m.node_tree.nodes},'links':sorted((l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier)for l in m.node_tree.links)}
 return out
def inventory(semantic_only=True):
 bpy.context.view_layer.update()
 arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE' and o.name=='Pilot')
 mats={m.name:json_digest(material_state(m))for m in bpy.data.materials};imgs={}
 for im in bpy.data.images:
  if im.source=='FILE':imgs[im.name]={'packed_sha':hash_bytes(bytes(im.packed_file.data))if im.packed_file else None,'size':list(im.size),'colorspace':im.colorspace_settings.name}
 meshes={o.name:mesh_state(o)for o in bpy.context.scene.objects if o.type=='MESH' and o.name!='Icosphere'}
 arms={'rest':{b.name:{'parent':b.parent.name if b.parent else None,'matrix':matrix(b.matrix_local),'deform':bool(b.use_deform)}for b in arm.data.bones},'pose':{b.name:{'basis':matrix(b.matrix_basis),'scale':list(b.scale)}for b in arm.pose.bones},'action':arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None,'track_names':[x.name for x in arm.animation_data.nla_tracks] if arm.animation_data else []}
 expected={}
 for o in bpy.context.scene.objects:
  if o.type!='MESH' or not o.data.shape_keys:continue
  k=o.data.shape_keys.key_blocks
  if 'Lips_part'in k:expected[o.name+':Lips_part']=hash_array(xyz(k[0])+np.float32(.90)*(xyz(k['Lips_part'])-xyz(k[0])))
  if 'Blink'in k and o.name in ['Upper_eyelid_skin','Upper_eyelid_skin_1','Lower_eyelid_skin','Lower_eyelid_skin_1']:expected[o.name+':Blink']=hash_array(xyz(k[0])+np.float32(.95)*(xyz(k['Blink'])-xyz(k[0])))
  if 'Blink'in k and o.name in ['Physical_tapered_upper_lash','Physical_tapered_upper_lash_1','Lower_waterline','Lower_waterline_1']:expected[o.name+':Blink']=hash_array(xyz(k[0])+np.float32(.98)*(xyz(k['Blink'])-xyz(k[0])))
 return {'mesh':meshes,'rig':arms,'actions':{a.name:json_digest(action_state(a))for a in bpy.data.actions},'materials':mats,'images':imgs,'expected_one_edit_targets':expected}
def evaluated_world(folder=None):
 # Existing complete facial morph state, and neutral. Temporary changes are not
 # saved; evaluated real meshes are not exported through GLB.
 out={}
 for label in ['neutral','blinkjaw']:
  for o in bpy.context.scene.objects:
   if o.type=='MESH' and o.data.shape_keys:
    for k in o.data.shape_keys.key_blocks[1:]:
     if k.name.startswith('Blink') or k.name=='Lips_part':k.value=float(label=='blinkjaw' and k.name in ['Blink','Lips_part'])
  bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();parts={};capture=[]
  for o in bpy.context.scene.objects:
   if o.type!='MESH' or o.name=='Icosphere':continue
   ev=o.evaluated_get(dg);mesh=ev.to_mesh();mesh.calc_loop_triangles();p=seq(mesh.vertices,'co',3,np.float32).astype(float);M=np.asarray(ev.matrix_world,dtype=float);P=p@M[:3,:3].T+M[:3,3];P=P[:,[0,2,1]];P[:,2]*=-1
   parts[o.name]={'world':hash_array(P.astype(np.float32)),'vertices':len(P),'bounds':[P.min(0).tolist(),P.max(0).tolist()]}
   if folder and o.name not in ['Hair','Temporal_roots','Torso','Legs','Coat','Pistol']:
    I=seq(mesh.loop_triangles,'vertices',3,np.int32);N=seq(mesh.vertices,'normal',3,np.float32).astype(float)@np.linalg.inv(M[:3,:3]);N=N[:,[0,2,1]];N[:,2]*=-1;N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-20);capture.append((o.name,P,I,N))
   ev.to_mesh_clear()
  if folder:
   keys={};names=[]
   for k,(name,P,I,N)in enumerate(capture):
    names.append(name);keys.update({f'P{k}':P,f'I{k}':I,f'N{k}':N})
   np.savez_compressed(Path(folder)/f'{label}-actual-evaluated-head.npz',names=np.asarray(names),**keys)
  out[label]=parts
 return out
