"""Ordinary Blender glTF consumer, native actual Lips_part and mesh/world readback, CPU Cycles."""
import bpy,sys,json,hashlib,argparse,time
from pathlib import Path
import numpy as np
from mathutils import Vector
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R));from glb_io import sha,read,head,EXPECTED
VIEWS=[('front',0,0,0.,False),('oblique',47,0,0.,False),('side',-83,0,0.,False),('mouth-rest',17,12,0.,True),('mouth-mid',17,12,.48,True),('mouth-open',17,12,1.,True)]
def setup(source,arm):
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.import_scene.gltf(filepath=str(source),merge_vertices=False)
 sc=bpy.context.scene
 face_candidates=[o for o in sc.objects if o.type=='MESH' and o.data.shape_keys and 'Lips_part' in o.data.shape_keys.key_blocks]
 assert len(face_candidates)==1,(arm,'native morph object',[(o.name,list(o.data.shape_keys.key_blocks.keys()) if o.data.shape_keys else None) for o in sc.objects if o.type=='MESH'])
 face=face_candidates[0];keys=face.data.shape_keys.key_blocks
 for o in sc.objects:
  if o.type=='ARMATURE':o.data.pose_position='REST'
  if o.type=='MESH':
   if o.name.split('.')[0] in ('Torso','Legs','Coat','Hair','Temporal_roots','Pistol'):o.hide_render=True
   if o.data.shape_keys:
    for k in o.data.shape_keys.key_blocks:
     if k.name!='Basis':k.value=0.
 # Actual original native materials and same shape keys. No custom source-color alterations.
 sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=32;sc.cycles.use_denoising=False
 sc.render.threads_mode='FIXED';sc.render.threads=2;sc.render.resolution_x=340;sc.render.resolution_y=340;sc.render.resolution_percentage=100
 sc.render.image_settings.file_format='PNG';sc.render.film_transparent=False
 sc.world=bpy.data.worlds.new('Study world');sc.world.color=(.14,.14,.14);sc.world.use_nodes=True;sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.7,.75,.82,1);sc.world.node_tree.nodes['Background'].inputs[1].default_value=.55
 sc.view_settings.view_transform='Standard';sc.view_settings.look='None';sc.view_settings.exposure=-2.0;sc.view_settings.gamma=1
 cam=bpy.data.cameras.new('Study camera');co=bpy.data.objects.new('Study camera',cam);sc.collection.objects.link(co);sc.camera=co;cam.type='ORTHO'
 def light(name,loc,energy,size,target):
  d=bpy.data.lights.new(name,type='AREA');d.energy=energy;d.shape='DISK';d.size=size;o=bpy.data.objects.new(name,d);sc.collection.objects.link(o);o.location=Vector(loc);o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
 light('Fixed key',(-.35,-.50,1.95),45,.65,(0,-.03,1.55));light('Fixed fill',(.55,-.30,1.75),22,.8,(0,-.02,1.55))
 j,b=read(source);n,p,A,F,T=head(j,b)
 def read_mesh():
  dp=bpy.context.evaluated_depsgraph_get();bpy.context.view_layer.update();e=face.evaluated_get(dp);m=e.to_mesh();m.calc_loop_triangles()
  P=np.asarray([list(e.matrix_world@v.co) for v in m.vertices]);I=np.asarray([list(t.vertices) for t in m.loop_triangles]);e.to_mesh_clear();return P,I
 P0,I0=read_mesh();keys['Lips_part'].value=1.;P1,I1=read_mesh();keys['Lips_part'].value=0.
 # Actual importer coordinates are converted to Blender rest world. Compare native shape displacement shape/amount.
 raw=D=T['POSITION'];d=P1-P0
 rec=dict(arm=arm,sourceSHA256=sha(source),ordinaryConsumer='Blender '+bpy.app.version_string+' standard glTF importer, native material, CPU Cycles head-only',nativeObject=face.name,nativeShapeKeys=list(keys.keys()),nativeMeshVertices=len(P0),nativeMeshTriangles=len(I0),rawGLBVertices=len(A['POSITION']),rawGLBTriangles=len(F),nativeWorldBounds0=[P0.min(0).tolist(),P0.max(0).tolist()],nativeShapeMovedVertices=int((np.linalg.norm(d,axis=1)>1e-8).sum()),nativeShapeMaxMoveM=float(np.linalg.norm(d,axis=1).max()),sourceTargetMaxMoveM=float(np.linalg.norm(raw,axis=1).max()),nativeTopologySameAtMorph=bool(np.array_equal(I0,I1)),nativeMaterialNames=[m.name for m in face.data.materials],vertexGroups=len(face.vertex_groups),armatureModifiers=sum(m.type=='ARMATURE' for m in face.modifiers),hiddenMeshes=[o.name for o in sc.objects if o.type=='MESH' and o.hide_render],views=[])
 return sc,co,keys,rec
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--arm',choices=['source','A','B'],required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
 fr=json.load(open(R/'candidate'/'freeze.json'));assert all(sha(R/k)==v for k,v in fr['files'].items());source=a.source if a.arm=='source' else R/'candidate'/f'{a.arm}-actual.glb'
 sc,co,keys,rec=setup(source,a.arm);out=R/'evaluation'/'native-render-exposure';out.mkdir(exist_ok=True)
 for name,yaw,pitch,w,zoom in VIEWS:
  keys['Lips_part'].value=w;bpy.context.view_layer.update()
  # glTF up Y → Blender Z; front +Z → Blender -Y. Same source physical framing for all.
  target=Vector((0.,-.075,1.48) if zoom else (0.,-.015,1.55));ya,pi=np.deg2rad([yaw,pitch]);eye=Vector((np.sin(ya)*np.cos(pi),-np.cos(ya)*np.cos(pi),np.sin(pi)))
  co.location=target+eye*.65;co.rotation_euler=(target-co.location).to_track_quat('-Z','Y').to_euler();co.data.ortho_scale=.105 if zoom else .25
  file=out/f'{a.arm}-{name}.png';sc.render.filepath=str(file);t=time.monotonic();bpy.ops.render.render(write_still=True)
  rec['views'].append(dict(name=name,yaw=yaw,pitch=pitch,weight=w,target=list(target),orthoScale=co.data.ortho_scale,sha256=sha(file),file=file.name,seconds=time.monotonic()-t))
  (out/f'{a.arm}-receipt.json').write_text(json.dumps(rec,indent=2));print('Rendered',a.arm,name,flush=True)
if __name__=='__main__':main()
