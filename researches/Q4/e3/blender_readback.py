"""Independent ordinary Blender glTF import and CPU render; exact candidate assets only."""
import bpy,json,hashlib,math,sys,os
from pathlib import Path
from mathutils import Vector
A=sys.argv[sys.argv.index('--')+1:];D=Path(A[0]).resolve();frozen=json.loads((D/'freeze.json').read_text());cfg=json.loads((Path(__file__).resolve().parent/'config.json').read_text());out=D/'blender-refined';out.mkdir(exist_ok=False);receipt={'renderer':'Blender Cycles CPU, generated candidate GLB native import, source actual head vertex color, no original full-role rig/textures/eyes; same fixed world camera and lighting across arms','blender':bpy.app.version_string,'arms':{}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def coords(v):return Vector((v[0],-v[2],v[1]))
for arm in ['A','B','C','D']:
 p=D/f'{arm}.glb';assert sha(p)==frozen[arm]['sha256'];bpy.ops.wm.read_factory_settings(use_empty=True);S=bpy.context.scene;S.render.fps=24;bpy.ops.import_scene.gltf(filepath=str(p));M=[o for o in S.objects if o.type=='MESH'];head=next(o for o in M if o.data.shape_keys and 'Lips_part' in o.data.shape_keys.key_blocks);assert len(head.data.vertices)==8954 and sum(len(f.vertices)-2 for f in head.data.polygons)==17904
 assert len(M)==(1 if arm=='A' else 4);pivot=next((o for o in S.objects if o.name=='JawPivot'),None);assert (pivot is None)==(arm=='A');r={'input_sha256':sha(p),'mesh_counts':[{ 'name':o.name,'verts':len(o.data.vertices),'triangles':sum(len(f.vertices)-2 for f in o.data.polygons)} for o in M],'head_shape_keys':[x.name for x in head.data.shape_keys.key_blocks],'actions':[a.name for a in bpy.data.actions],'poses':[],'renders':[]};receipt['arms'][arm]=r
 # Blender glTF importer imports a 1-second 24 fps action at frame 0 and 24; read actual ranges.
 ranges=[list(a.frame_range) for a in bpy.data.actions];start=min(q[0] for q in ranges);end=max(q[1] for q in ranges);assert end>start;r['frame_range']=[start,end]
 for w in [0,.5,1]:
  frame=start+(end-start)*w;S.frame_set(int(frame),subframe=frame-int(frame));bpy.context.view_layer.update();val=head.data.shape_keys.key_blocks['Lips_part'].value;assert abs(val-w)<1e-4,(arm,w,val)
  r['poses'].append({'w':w,'native_morph':val,'native_jaw_matrix':[[float(x) for x in row] for row in pivot.matrix_world] if pivot else None})
 # Render a representative reader comparison in actual ordinary independent consumer.
 if arm not in ['A','C','D']:continue
 S.render.engine='CYCLES';S.cycles.device='CPU';S.cycles.samples=48;S.cycles.use_denoising=False;S.render.resolution_x=S.render.resolution_y=320;S.render.resolution_percentage=100;S.render.image_settings.file_format='PNG';S.render.film_transparent=False;S.view_settings.view_transform='Standard';S.view_settings.look='None';S.world=bpy.data.worlds.new('World');S.world.use_nodes=True;S.world.node_tree.nodes['Background'].inputs[0].default_value=(.36,.40,.44,1);S.world.node_tree.nodes['Background'].inputs[1].default_value=.30
 target=coords(cfg['view_target_m'])
 camdata=bpy.data.cameras.new('Fixed ortho');cam=bpy.data.objects.new('Fixed ortho',camdata);S.collection.objects.link(cam);S.camera=cam;camdata.type='ORTHO';camdata.ortho_scale=cfg['ortho_height_m'];camdata.lens=55;camdata.clip_start=.001;camdata.clip_end=10
 def light(name,vec,energy,size):
  ld=bpy.data.lights.new(name,'AREA');ld.energy=energy;ld.shape='DISK';ld.size=size;ob=bpy.data.objects.new(name,ld);S.collection.objects.link(ob);ob.location=target+coords(vec);ob.rotation_euler=(target-ob.location).to_track_quat('-Z','Y').to_euler()
 light('Key',[-.28,.35,.40],2.0,.36);light('Fill',[.26,.04,.26],.8,.32)
 for wi,w in [(0,0),(2,1)]:
  if arm=='A' and w==0:continue
  frame=start+(end-start)*w;S.frame_set(int(frame),subframe=frame-int(frame))
  for vi,(yaw,pitch) in enumerate(cfg['view_yaw_pitch'][:2]):
   a,b=math.radians(yaw),math.radians(pitch);e=[math.sin(a)*math.cos(b),math.sin(b),math.cos(a)*math.cos(b)];cam.location=target+coords(e)*.5;cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();f=out/f'{arm}-w{wi}-v{vi}.png';S.render.filepath=str(f);bpy.ops.render.render(write_still=True);r['renders'].append({'file':f.name,'sha256':sha(f),'w':w,'yaw':yaw,'pitch':pitch})
 (out/'receipt.partial.json').write_text(json.dumps(receipt,indent=2)+'\n');print('ACTUAL_NATIVE_ARM',arm,flush=True)
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('ALL ACTUAL NATIVE IMPORTS VERIFIED',flush=True)
