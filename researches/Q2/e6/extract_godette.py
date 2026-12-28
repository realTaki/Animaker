import bpy,json,collections,sys,pathlib
from mathutils import Vector
out=[]
dg=bpy.context.evaluated_depsgraph_get()
for name in ('head','ear','eyes','eyelashes','eyebrows','mouth','Cylinder.002'):
 o=bpy.data.objects[name]; ev=o.evaluated_get(dg);me=ev.to_mesh();me.calc_loop_triangles()
 raw=[tuple(ev.matrix_world@v.co) for v in me.vertices]
 # face positive Z, Y up, physical X unchanged; proper rigid basis.
 P=[(x,z,-y) for x,y,z in raw]
 N=[tuple(ev.matrix_world.to_3x3().inverted().transposed()@v.normal) for v in me.vertices];N=[(x,z,-y) for x,y,z in N]
 I=[tuple(t.vertices) for t in me.loop_triangles]
 out.append(dict(name=name,node=name,material=name,P=P,I=I,N=N,polygons=[tuple(f.vertices) for f in me.polygons],sourceV=len(o.data.vertices),sourceFaces=dict(collections.Counter(len(f.vertices) for f in o.data.polygons)),modifiers=[m.type for m in o.modifiers],evalV=len(me.vertices),evalFaces=dict(collections.Counter(len(f.vertices) for f in me.polygons)),evalT=len(I)))
 ev.to_mesh_clear()
pathlib.Path(__file__).resolve().parent.joinpath('godette-head-private.json').write_text(json.dumps(out))
print([(q['name'],q['sourceV'],q['sourceFaces'],q['evalV'],q['evalFaces'],q['evalT'],q['modifiers']) for q in out])
