"""One actual native training pose from Blender stock 5.2.6; local corrective teacher is Preserve Volume."""
import sys,json,hashlib,math
from pathlib import Path
import bpy,numpy as np
R=Path(__file__).resolve().parent
def read(o):
 bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dep);m=ev.to_mesh();a=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',a);m.calc_loop_triangles();f=np.empty(len(m.loop_triangles)*3,np.int32);m.loop_triangles.foreach_get('vertices',f);ev.to_mesh_clear()
 return a.reshape(-1,3),f.reshape(-1,3)
def pose(arm,clip,t):
 d=arm.animation_data;assert d
 for tr in d.nla_tracks:tr.mute=True
 d.action=bpy.data.actions[clip];slot=[s for s in d.action.slots if s.target_id_type=='OBJECT'];assert len(slot)==1;d.action_slot=slot[0]
 s=bpy.context.scene;fr=t*s.render.fps/s.render.fps_base;k=math.floor(fr);s.frame_set(k,subframe=fr-k);bpy.context.view_layer.update()
 return fr
def main():
 src=Path(sys.argv[-1]);p=json.loads((R/'protocol.json').read_text());assert bpy.app.version[:3]==(5,2,6) and hashlib.sha256(src.read_bytes()).hexdigest()==p['sourceSHA256']
 bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(src),merge_vertices=False)
 arm=bpy.data.objects['Pilot'];arm.data.pose_position='POSE';fr=pose(arm,p['training']['clip'],p['training']['time'])
 def W(n):return np.array(arm.matrix_world@arm.pose.bones[n].head)
 joints=np.asarray([W(n) for n in ('upperarm_l','lowerarm_l','hand_l')])
 x=joints[1]-joints[0];y=joints[2]-joints[1];angle=np.rad2deg(np.arccos(np.clip(x@y/np.linalg.norm(x)/np.linalg.norm(y),-1,1)))
 assert abs(angle-p['training']['angleDeg'])<.02
 rows={};data={}
 for name in ('Torso','Coat'):
  o=bpy.data.objects[name];assert np.max(np.abs(np.array(o.matrix_world)-np.eye(4)))<1e-6
  mod=[m for m in o.modifiers if m.type=='ARMATURE'];assert len(mod)==1
  m=mod[0];old=m.use_deform_preserve_volume
  m.use_deform_preserve_volume=False;A,F=read(o)
  m.use_deform_preserve_volume=True;D,G=read(o);m.use_deform_preserve_volume=old
  assert np.array_equal(F,G);data[name+'_A']=A;data[name+'_DQ']=D;data[name+'_I']=F
  p0=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',p0);data[name+'_base']=p0.reshape(-1,3)
  rows[name]=dict(vertices=len(A),triangles=len(F),sourcePreserveVolume=bool(old),teacherNativeMaxDifferenceMm=float(np.linalg.norm(A-D,axis=1).max()*1000))
 out=R/'candidate';out.mkdir(exist_ok=False);np.savez_compressed(out/'training-private.npz',**data)
 (out/'teacher-receipt.json').write_text(json.dumps(dict(sourceSHA256=p['sourceSHA256'],version=bpy.app.version_string,build=bpy.app.build_hash.decode(),training=p['training'],actualFrame=fr,actualAngleDeg=float(angle),rows=rows,teacherArraySHA256=hashlib.sha256((out/'training-private.npz').read_bytes()).hexdigest()),indent=2));print('ACTUAL TEACHER',rows,angle,flush=True)
if __name__=='__main__':main()
