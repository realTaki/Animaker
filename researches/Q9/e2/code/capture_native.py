"""Ordinary supported stock Blender readback and paired actual native visible sleeve + skin clay at frozen native key times."""
import argparse,json,sys,hashlib,time,math
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector,Matrix
from teacher_blender import pose
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def get_mesh(name,n):
 hits=[o for o in bpy.context.scene.objects if o.type=='MESH' and len(o.data.vertices)==n]
 assert len(hits)==1,(name,len(hits));return hits[0]
def read(o):
 bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dg);m=ev.to_mesh();p=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',p);m.calc_loop_triangles();F=np.empty(len(m.loop_triangles)*3,np.int32);m.loop_triangles.foreach_get('vertices',F);ev.to_mesh_clear();p=p.reshape(-1,3);M=np.array(ev.matrix_world);return p@M[:3,:3].T+M[:3,3],F.reshape(-1,3)
def cv(p):return Vector((p[0],-p[2],p[1]))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--arm',choices=['A','B'],required=True);a=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
 fr=json.load(open(R/'candidate'/'freeze.json'));assert all(sha(R/k)==v for k,v in fr['files'].items());p=json.load(open(R/'protocol.json'));camrows=json.load(open(R/'candidate'/'camera-plan.json'))
 source=a.source if a.arm=='A' else R/'candidate'/'B-corrected.glb';assert sha(source)==(p['sourceSHA256'] if a.arm=='A' else fr['candidateSHA256'])
 bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(source),merge_vertices=False)
 arm=bpy.data.objects['Pilot'];arm.data.pose_position='POSE';objs={'Torso':get_mesh('Torso',26579),'Coat':get_mesh('Coat',36683)}
 for o in bpy.context.scene.objects:
  if o.type=='MESH':o.hide_render=o not in objs.values()
 for n,o in objs.items():
  mods=[m for m in o.modifiers if m.type=='ARMATURE'];assert len(mods)==1 and not mods[0].use_deform_preserve_volume
 s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=16;s.cycles.use_denoising=False;s.render.threads_mode='FIXED';s.render.threads=2
 s.render.resolution_x=320;s.render.resolution_y=320;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG'
 s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=-1.;s.view_settings.gamma=1
 s.world=bpy.data.worlds.new('Joint study ambient');s.world.use_nodes=True;s.world.node_tree.nodes['Background'].inputs[0].default_value=(.67,.73,.84,1);s.world.node_tree.nodes['Background'].inputs[1].default_value=.55
 cd=bpy.data.cameras.new('Joint fixed native camera');co=bpy.data.objects.new('Joint fixed native camera',cd);s.collection.objects.link(co);s.camera=co;cd.type='ORTHO';cd.ortho_scale=.27
 def light(n,en,size):
  d=bpy.data.lights.new(n,type='AREA');d.energy=en;d.shape='DISK';d.size=size;o=bpy.data.objects.new(n,d);s.collection.objects.link(o);return o
 lk=light('Fixed view key',22,.40);lf=light('Fixed view fill',10,.55)
 clay=bpy.data.materials.new('Diagnostic clay (render-only)');clay.diffuse_color=(.68,.64,.59,1);clay.use_nodes=True;mat=clay.node_tree.nodes.get('Principled BSDF');mat.inputs['Base Color'].default_value=(.68,.64,.59,1);mat.inputs['Roughness'].default_value=.85
 torso=objs['Torso'];coat=objs['Coat'];slots=list(torso.data.materials);out=R/'evaluation'/'native';out.mkdir(exist_ok=True);rec=[];arrays={}
 for row in camrows:
  clip=row['clip'];tt=row['time'];act=bpy.data.actions[clip]
  if a.arm=='B':
   for n,o in objs.items():
    key=o.data.shape_keys;assert 'Elbow_L_volume_corrective' in key.key_blocks
    ad=key.animation_data;assert ad
    for tr in ad.nla_tracks:tr.mute=True
    candidates=[st for tr in ad.nla_tracks for st in tr.strips if st.action==act];assert len(candidates)==1
    ad.action=act;ad.action_slot=candidates[0].action_slot
  fr0=pose(arm,clip,tt)
  ri={'clip':clip,'nativeFrame':fr0,'sourceTime':tt,'poses':{},'renders':[]}
  for n,o in objs.items():
   P,F=read(o);arrays[f'{clip}_{n}_P']=P.astype(np.float32);arrays[f'{clip}_{n}_I']=F.astype(np.int32)
   v=float(o.data.shape_keys.key_blocks['Elbow_L_volume_corrective'].value) if a.arm=='B' else 0.
   ri['poses'][n]=dict(actualNativeMeshName=o.name,actualVertices=len(P),actualTriangles=len(F),actualMorphWeight=v,vertexGroups=len(o.vertex_groups),armatureModifiers=sum(m.type=='ARMATURE' for m in o.modifiers))
  target=cv(row['target']);eye=cv(row['direction']).normalized();up=cv(row['up']).normalized();right=up.cross(eye).normalized();up=eye.cross(right).normalized()
  co.location=target+.65*eye;co.rotation_euler=Matrix((right,up,eye)).transposed().to_euler()
  for lo,x,y,z in ((lk,-.30,.25,.45),(lf,.35,-.12,.32)):
   lo.location=target+x*right+y*up+z*eye;lo.rotation_euler=(target-lo.location).to_track_quat('-Z','Y').to_euler()
  for mode in ('native','skin_clay'):
   coat.hide_render=mode=='skin_clay'
   if mode=='skin_clay':
    torso.data.materials.clear();torso.data.materials.append(clay)
   path=out/f'{a.arm}-{clip}-{mode}.png';s.render.filepath=str(path);t=time.monotonic();bpy.ops.render.render(write_still=True)
   ri['renders'].append(dict(mode=mode,file=path.name,sha256=sha(path),seconds=time.monotonic()-t))
   if mode=='skin_clay':
    torso.data.materials.clear()
    for m in slots:torso.data.materials.append(m)
  coat.hide_render=False;rec.append(ri);print('NATIVE',a.arm,clip,ri['poses'],flush=True)
  (out/f'{a.arm}-receipt.json').write_text(json.dumps(dict(sourceSHA256=sha(source),stockVersion=bpy.app.version_string,actualSameSourceAction=True,nativePoseRows=rec),indent=2))
 np.savez_compressed(out/f'{a.arm}-readback-private.npz',**arrays)
if __name__=='__main__':main()
