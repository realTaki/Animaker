# Blender standalone. Candidate-derived geometry only.
import bpy,numpy as np,sys,time,json
from pathlib import Path
D=Path(sys.argv[sys.argv.index('--')+1]);bpy.ops.wm.read_factory_settings(use_empty=True)
for name in ['A','B']:
 t=time.perf_counter();c=time.process_time();a=np.load(D/f'{name}-raw.npz');v=a['V'];f=a['F']
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update();ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob);bpy.context.view_layer.objects.active=ob;ob.select_set(True)
 mod=ob.modifiers.new('same 1200 triangle budget','DECIMATE');mod.decimate_type='COLLAPSE';mod.ratio=min(1.,1200/len(f));mod.use_collapse_triangulate=True;bpy.ops.object.modifier_apply(modifier=mod.name)
 mesh=ob.data;mesh.calc_loop_triangles();P=np.array([list(x.co) for x in mesh.vertices],float);F=np.array([list(x.vertices)for x in mesh.loop_triangles],np.int32)
 np.savez_compressed(D/f'{name}-final.npz',V=P,F=F)
 (D/f'{name}-final.json').write_text(json.dumps(dict(rawTriangles=len(f),V=len(P),T=len(F),wallSeconds=time.perf_counter()-t,cpuSeconds=time.process_time()-c,blender=bpy.app.version_string),indent=1))
 print(name,len(P),len(F),flush=True);ob.select_set(False)
