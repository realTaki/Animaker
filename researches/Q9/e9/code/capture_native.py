"""Actual standard supported stock Blender native original role and replacement poses; fixed source hand registration."""
import bpy,numpy as np,sys,json,hashlib,time,math,argparse
from mathutils import Vector,Matrix
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cv(p):return Vector((p[0],-p[2],p[1]))
def read(o):
 bpy.context.view_layer.update();ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh();p=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',p);m.calc_loop_triangles();I=np.empty(len(m.loop_triangles)*3,np.int32);m.loop_triangles.foreach_get('vertices',I);ev.to_mesh_clear();M=np.array(ev.matrix_world);p=p.reshape(-1,3);return p@M[:3,:3].T+M[:3,3],I.reshape(-1,3)
def pose(arm,clip,t):
 d=arm.animation_data
 for x in d.nla_tracks:x.mute=True
 if clip=='bind':d.action=None;arm.data.pose_position='REST';bpy.context.view_layer.update();return 0.
 arm.data.pose_position='POSE';d.action=bpy.data.actions[clip];ss=[x for x in d.action.slots if x.target_id_type=='OBJECT'];assert len(ss)==1;d.action_slot=ss[0]
 sc=bpy.context.scene;fr=t*sc.render.fps/sc.render.fps_base;k=math.floor(fr);sc.frame_set(k,subframe=fr-k);bpy.context.view_layer.update();return fr
def unit(x):return x/np.linalg.norm(x)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--arm',choices=['source','A','B'],required=True);a=ap.parse_args(sys.argv[sys.argv.index('--')+1:]);fr=json.load(open(R/'candidate'/'freeze.json'));assert all(sha(R/k)==v for k,v in fr['files'].items())
 prot=json.load(open(R/'prospective-plan.json'));rows=[dict(clip='bind',timeSeconds=0),*prot['actualHeldPoses']];D=np.load(R/'evaluation'/'posed-private.npz');G=np.load(R/'source'/'hand-private.npz')
 asset=a.source if a.arm=='source' else R/'candidate'/f'{a.arm}-native.glb';assert sha(asset)==(prot['actualInputs']['sourceGLBSHA256'] if a.arm=='source' else fr['actualNative'][a.arm]);bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(asset),merge_vertices=False)
 arm=bpy.data.objects['Pilot'];torso=bpy.data.objects['Torso'];assert torso.type=='MESH' and len(torso.vertex_groups)==158;assert sum(m.type=='ARMATURE' for m in torso.modifiers)==1
 for o in bpy.context.scene.objects:
  if o.type=='MESH':o.hide_render=o.name not in ('Torso','Coat','Pistol')
 sc=bpy.context.scene;sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=16;sc.cycles.use_denoising=False;sc.render.threads_mode='FIXED';sc.render.threads=2;sc.render.resolution_x=320;sc.render.resolution_y=320;sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG'
 sc.view_settings.view_transform='Standard';sc.view_settings.look='None';sc.view_settings.exposure=-1.8;sc.view_settings.gamma=1
 sc.world=bpy.data.worlds.new('Hand study ambient');sc.world.use_nodes=True;sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.67,.73,.84,1);sc.world.node_tree.nodes['Background'].inputs[1].default_value=.55
 cd=bpy.data.cameras.new('Common hand camera');co=bpy.data.objects.new('Common hand camera',cd);sc.collection.objects.link(co);sc.camera=co;cd.type='ORTHO';cd.ortho_scale=.24
 def light(n,en,size):
  d=bpy.data.lights.new(n,type='AREA');d.energy=en;d.shape='DISK';d.size=size;o=bpy.data.objects.new(n,d);sc.collection.objects.link(o);return o
 lk=light('Native fixed key',14,.35);lf=light('Native fixed fill',8,.45);out=R/'evaluation'/'native';out.mkdir(exist_ok=True);rec=[];arrays={}
 center=np.array([.04,-.004,.006])
 for row in rows:
  clip=row['clip'];frame=pose(arm,clip,row['timeSeconds']);P,I=read(torso);arrays[f'{clip}_P']=P.astype(np.float32);arrays[f'{clip}_I']=I.astype(np.int32)
  q=dict(clip=clip,actualFrame=frame,vertices=len(P),triangles=len(I),vertexGroups=len(torso.vertex_groups),renders=[]);o=D[f'{clip}_origin'];M=D[f'{clip}_frame'];target=cv(o+M@center)
  views=[('dorsal',[0,1,0]),('oblique',[0,.75,.65]),('lateral',[0,0,1])] if clip=='bind' else [('dorsal',[0,1,0])]
  for vname,d in views:
   v=unit(np.asarray(d,float));right=unit(np.cross(np.cross(v,[1,0,0]),v));up=np.cross(v,right);eye=cv(M@v).normalized();rt=cv(M@right).normalized();uu=cv(M@up).normalized()
   co.location=target+.65*eye;co.rotation_euler=Matrix((rt,uu,eye)).transposed().to_euler()
   for lo,x,y,z in ((lk,-.28,.2,.40),(lf,.28,-.10,.30)):
    lo.location=target+x*rt+y*uu+z*eye;lo.rotation_euler=(target-lo.location).to_track_quat('-Z','Y').to_euler()
   file=out/f'{a.arm}-{clip}-{vname}.png';sc.render.filepath=str(file);t=time.monotonic();bpy.ops.render.render(write_still=True);q['renders'].append(dict(view=vname,file=file.name,sha256=sha(file),seconds=time.monotonic()-t))
  rec.append(q);(out/f'{a.arm}-receipt.json').write_text(json.dumps(dict(sourceSHA256=sha(asset),stockVersion=bpy.app.version_string,poses=rec),indent=2));print('NATIVE',a.arm,clip,q['vertices'],q['triangles'],flush=True)
 np.savez_compressed(out/f'{a.arm}-readback-private.npz',**arrays)
if __name__=='__main__':main()
