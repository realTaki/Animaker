"""Stock Blender 5.2.6 actual imported armature actions, true evaluated meshes and fixed views."""
import bpy,numpy as np,sys,time,json,math,hashlib
from pathlib import Path
from mathutils import Vector,Matrix
D=Path(__file__).resolve().parent;P=json.loads((D/'prospective-plan.json').read_text());C=D/'candidate';O=D/'evaluation'/'native'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def read(o):
 bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);m=ev.to_mesh();x=np.empty(3*len(m.vertices),np.float32);m.vertices.foreach_get('co',x);m.calc_loop_triangles();F=np.empty(3*len(m.loop_triangles),np.int32);m.loop_triangles.foreach_get('vertices',F);ev.to_mesh_clear();M=np.array(ev.matrix_world);return x.reshape(-1,3)@M[:3,:3].T+M[:3,3],F.reshape(-1,3)
def pose(o,clip,t):
 d=o.animation_data;assert d
 for tr in d.nla_tracks:tr.mute=True
 act=bpy.data.actions[clip];slots=[s for s in act.slots if s.target_id_type=='OBJECT'];assert len(slots)==1
 d.action=act;d.action_slot=slots[0];s=bpy.context.scene;fr=t*s.render.fps/s.render.fps_base;k=math.floor(fr);s.frame_set(k,subframe=fr-k);bpy.context.view_layer.update();return fr
def cv(v):return Vector((v[0],-v[2],v[1]))
def main():
 fr=json.loads((C/'freeze.json').read_text());assert all(sha(D/k)==v for k,v in fr['files'].items());assert tuple(bpy.app.version[:3])==(5,2,6)
 # Ordinary native clip evaluation, no topology or bone changes.
 bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(C/'retarget.glb'),merge_vertices=False)
 hits=[o for o in bpy.context.scene.objects if o.type=='ARMATURE' and all(n in o.pose.bones for n in ('root','pelvis','thigh_l','calf_l','foot_l','thigh_r','foot_r'))];assert len(hits)==1,[o.name for o in hits]
 arm=hits[0];arm.data.pose_position='POSE';names=['Bare leg','Suede boot','Boot welt and sole','Outsole'];N={n+' '+side:bpy.data.objects.get(n+' '+side) for side in 'lr' for n in names};assert all(o is not None and o.type=='MESH' for o in N.values()),list(N.keys())
 for name,o in N.items():
  mods=[m for m in o.modifiers if m.type=='ARMATURE'];assert len(mods)==1 and mods[0].object==arm and not mods[0].use_deform_preserve_volume,(name,mods)
 for o in bpy.context.scene.objects:
  if o.type=='MESH':o.hide_render=o not in N.values()
 clipA='Q4e7_A_RestAxis_Walk';clipB='Q4e7_B_BoundedContact_Walk'
 anchors={}
 for side in 'lr':
  z=P['fixedMaterialContact'][side];pose(arm,clipA,z['actualAnchorTime']);x,F=read(N['Outsole '+side]);assert F[z['anchorFace']].tolist()==z['anchorIndices'];pa=x[F[z['anchorFace']]].mean(0);pa[2]=0
  p=z['actualAnchorTime']/.93+.66-P['source']['footfallStarts'][side];anchors[side]=(pa,math.floor(p))
 s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=12;s.cycles.use_denoising=False;s.render.threads_mode='FIXED';s.render.threads=2;s.render.resolution_x=320;s.render.resolution_y=340;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG'
 s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=-.4;s.view_settings.gamma=1
 world=bpy.data.worlds.new('Fixed contact studio');world.use_nodes=True;world.node_tree.nodes['Background'].inputs[0].default_value=(.75,.79,.85,1);world.node_tree.nodes['Background'].inputs[1].default_value=.55;s.world=world
 def mat(name,col):
  m=bpy.data.materials.new(name);m.diffuse_color=(*col,1);m.use_nodes=True;q=m.node_tree.nodes.get('Principled BSDF');q.inputs['Base Color'].default_value=(*col,1);q.inputs['Roughness'].default_value=.94;return m
 ground=mat('Diagnostic floor y=0',(.36,.40,.44));marker=mat('Diagnostic fixed material anchor',(.94,.43,.08))
 bpy.ops.mesh.primitive_plane_add(size=15,location=(0,0,0));floor=bpy.context.object;floor.name='Diagnostic authored ground plane';floor.data.materials.append(ground)
 rings={}
 for side in 'lr':
  v=[];faces=[]
  for k in range(48):
   t=2*math.pi*k/48
   for r in (.025,.030):v.append((r*math.cos(t),r*math.sin(t),.0005))
  for k in range(48):a=2*k;b=2*((k+1)%48);faces.append((a,b,b+1,a+1))
  m=bpy.data.meshes.new('Ground reference marker '+side);m.from_pydata(v,[],faces);o=bpy.data.objects.new('Ground reference marker '+side,m);s.collection.objects.link(o);o.data.materials.append(marker);rings[side]=o
 cd=bpy.data.cameras.new('Fixed root-follow diagnostic');co=bpy.data.objects.new('Fixed root-follow diagnostic',cd);s.collection.objects.link(co);s.camera=co;cd.type='ORTHO';cd.ortho_scale=1.22
 def light(n,en,size):
  d=bpy.data.lights.new(n,type='AREA');d.energy=en;d.shape='DISK';d.size=size;o=bpy.data.objects.new(n,d);s.collection.objects.link(o);return o
 lk=light('Fixed key',88,2.);lf=light('Fixed fill',44,2.5)
 tt=np.asarray([r['t'] for r in json.loads((C/'bake-receipt.json').read_text())['rows']],float);mid=(tt[:-1]+tt[1:])/2
 O.mkdir(exist_ok=False);rea=[];arr={}
 for label,clip in [('A',clipA),('B',clipB)]:
  for i in P['held']['physicalAndNativeSampleIntervals']:
   t=float(mid[i]);f=pose(arm,clip,t);ro=dict(arm=label,clip=clip,index=i,time=t,frame=f,meshes={},renders=[])
   for n,o in N.items():
    x,F=read(o);key=f'{label}_{i}_{n.replace(" ","_")}';arr[key+'_P']=x.astype(np.float64);arr[key+'_I']=F
    ro['meshes'][n]=dict(vertices=len(x),triangles=len(F),vertexGroups=len(o.vertex_groups))
   if i in (3,44,51,80):
    # Fixed common author root-follow, ground target independent of camera.
    target=cv((0,.43,1.45*t))
    for side in 'lr':
     pa,ordinal=anchors[side];p=t/.93+.66-P['source']['footfallStarts'][side];step=math.floor(p);u=(p-step)/.55;rings[side].hide_render=not(.18<=u<=.54);rings[side].location=Vector(pa+np.array([0,-(step-ordinal)*1.45*.93,0]))
    for mode,direction in [('side',(1,.035,.0)),('oblique',(.74,.075,.67))]:
     eye=cv(direction).normalized();up=cv((0,1,0)).normalized();right=up.cross(eye).normalized();up=eye.cross(right).normalized()
     co.location=target+2.7*eye;co.rotation_euler=Matrix((right,up,eye)).transposed().to_euler()
     for lo,X,Y,Z in ((lk,-.80,.85,1.25),(lf,.85,.3,.90)):
      lo.location=target+X*right+Y*up+Z*eye;lo.rotation_euler=(target-lo.location).to_track_quat('-Z','Y').to_euler()
     path=O/f'{label}-{i}-{mode}.png';s.render.filepath=str(path);ts=time.monotonic();bpy.ops.render.render(write_still=True);ro['renders'].append(dict(mode=mode,file=path.name,sha256=sha(path),seconds=time.monotonic()-ts))
   rea.append(ro);print('NATIVE',label,i,'time',t,'meshes',len(ro['meshes']),flush=True)
   write(O/'native-receipt.json',dict(stockVersion=bpy.app.version_string,build=bpy.app.build_hash.decode(),candidateSHA256=sha(C/'retarget.glb'),originalNewActions=[clipA,clipB],actualArmature=arm.name,rows=rea))
 np.savez_compressed(O/'native-readback-private.npz',**arr)
if __name__=='__main__':main()
