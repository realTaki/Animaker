import bpy,json,math
from pathlib import Path
from collections import defaultdict
from mathutils import Vector
p=Path(__file__).resolve().parent;bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.fbx(filepath=str(p/'Lumine-default-mesh.fbx'),use_anim=False,use_image_search=False,use_custom_normals=True)
raw=json.load(open(p/'private-inspection-arrays.json'));by={m['name']:m for m in raw};r={}
for o in bpy.context.scene.objects:
 if o.type!='MESH':continue
 m=o.data;m.calc_loop_triangles();W=o.matrix_world;N=W.to_3x3().inverted_safe().transposed();
 normal_matrix=lambda v:(N@v).normalized();verts=[W@v.co for v in m.vertices];avg=[Vector((0,0,0))for v in verts]
 for t in m.loop_triangles:
  a,b,c=map(lambda i:verts[i],t.vertices);n=(b-a).cross(c-a)
  for i in t.vertices: avg[i]+=n
 avg=[v.normalized() for v in avg]
 source=[];geom=[];degrees=[]
 for t in m.loop_triangles:
  ss=[normal_matrix(m.corner_normals[l].vector) for l in t.loops];gg=[avg[i]for i in t.vertices];source.append([list(x)for x in ss]);geom.append([list(x)for x in gg]);degrees.extend(math.degrees(math.acos(max(-1,min(1,a.dot(b)))))for a,b in zip(ss,gg))
 degrees.sort();n=len(degrees);qu=lambda p:degrees[int((n-1)*p)];r[o.name]={'hasCustomNormals':m.has_custom_normals,'normalDomain':m.normals_domain,'cornerSamples':n,'medianDegreeFromAreaWeightedGeometricPerIndex':qu(.5),'p95Degree':qu(.95),'maxDegree':degrees[-1],'above15Deg':sum(x>15 for x in degrees),'above30Deg':sum(x>30 for x in degrees)}
 by[o.name]['sourceCornerNormals']=source;by[o.name]['geometricCornerNormals']=geom
(p/'private-inspection-with-normals.json').write_text(json.dumps(raw,separators=(',',':')));(p/'normal-comparison-observed.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
