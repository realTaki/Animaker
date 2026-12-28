import bpy,sys,json,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
from mathutils import Vector
p=Path(__file__).resolve().parent;fp=p/'Lumine-default-mesh.fbx'
bpy.ops.wm.read_factory_settings(use_empty=True)
# The normal built-in Blender FBX importer, no website add-on or asset scripts.
bpy.ops.import_scene.fbx(filepath=str(fp),use_custom_normals=True,use_anim=False,use_image_search=False)
print('ACTUAL_BLENDER',bpy.app.version_string,flush=True)
records=[];mesh_export=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH':continue
 m=o.data;m.calc_loop_triangles();M=o.matrix_world
 world=[list(M@v.co)for v in m.vertices];loc=[list(v.co)for v in m.vertices]
 faces=[list(f.vertices)for f in m.polygons];tris=[list(f.vertices)for f in m.loop_triangles];poly_mats=[x.material_index for x in m.polygons];tri_mats=[x.material_index for x in m.loop_triangles];names=[s.material.name if s.material else None for s in o.material_slots]
 ed=defaultdict(list);adj=[set()for v in world]
 for i,f in enumerate(faces):
  for a,b in zip(f,f[1:]+f[:1]):ed[tuple(sorted((a,b)))].append((a,b));adj[a].add(b);adj[b].add(a)
 def count_components(ad,subset):
  seen=set();sizes=[]
  for v in subset:
   if v in seen:continue
   st=[v];seen.add(v);n=0
   while st:
    u=st.pop();n+=1
    for w in ad[u]:
     if w in subset and w not in seen:seen.add(w);st.append(w)
   sizes.append(n)
  return sorted(sizes,reverse=True)
 used=set(v for f in faces for v in f);borders=[e for e,q in ed.items() if len(q)==1];bd=defaultdict(set)
 for a,b in borders:bd[a].add(b);bd[b].add(a)
 edge_components=count_components(bd,set(bd));nonm=sum(len(q)>2 for q in ed.values());same=sum(len(q)==2 and q[0]==q[1]for q in ed.values())
 bounds=[list(map(min,zip(*world))),list(map(max,zip(*world)))];materials=[]
 for i,name in enumerate(names):
  ff=[k for k,q in enumerate(poly_mats) if q==i];tt=[k for k,q in enumerate(tri_mats) if q==i];vs=set(v for k in ff for v in faces[k]);materials.append(dict(slot=i,name=name,polygons=len(ff),triangles=len(tt),referencedVertices=len(vs)))
 r=dict(name=o.name,data=m.name,vertices=len(world),edges=len(m.edges),polygons=len(faces),faceSizes=dict(Counter(str(len(f))for f in faces)),triangles=len(tris),usedVertices=len(used),connectedComponents=count_components(adj,used),openBoundaryEdges=len(borders),boundaryComponents=edge_components,boundaryDegreeHistogram=dict(Counter(str(len(q))for q in bd.values())),nonManifoldEdgeCount=nonm,sameOrientationSharedEdgeCount=same,uvLayers=[x.name for x in m.uv_layers],colorAttributes=[x.name for x in m.color_attributes],shapeKeys=[x.name for x in m.shape_keys.key_blocks]if m.shape_keys else [],weights=len(o.vertex_groups),parent=o.parent.name if o.parent else None,materials=materials,worldBounds=bounds)
 records.append(r);mesh_export.append(dict(name=o.name,vertices=world,faces=faces,polyMaterial=poly_mats,triangles=tris,triMaterial=tri_mats,materialNames=names,originalLocalVertices=loc))
 print(o.name,r['vertices'],r['polygons'],r['triangles'],'mat',[(a['name'],a['triangles'])for a in materials],'boundaries',r['openBoundaryEdges'],r['boundaryComponents'],'bbox',bounds,flush=True)
raw=None
try:
 from io_scene_fbx.parse_fbx import parse
 root,ver=parse(str(fp));stack=[root];geo=[]
 while stack:
  el=stack.pop();stack.extend(el.elems)
  if el.id==b'Geometry':
   sub={v.id:v for v in el.elems};V=sub.get(b'Vertices');idx=sub.get(b'PolygonVertexIndex')
   if V and idx:
    pp=V.props[0];ii=idx.props[0];sizes=[];n=0
    for k in ii:
     n+=1
     if int(k)<0:sizes.append(n);n=0
    geo.append({'id':int(el.props[0]),'name':str(el.props[1]),'controlPoints':len(pp)//3,'polygons':len(sizes),'sizes':dict(Counter(str(x)for x in sizes)),'trianglesIfFan':sum(x-2 for x in sizes)})
 raw={'version':ver,'geometries':geo}
except Exception as e:raw={'error':str(e)}
other=[{'name':o.name,'type':o.type,'bones':len(o.data.bones)if o.type=='ARMATURE'else None}for o in bpy.context.scene.objects if o.type!='MESH']
out=dict(source='Public HJT Studio Lumine Default pack, only FBX selected, publisher assets not open source',sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),bytes=fp.stat().st_size,blenderVersion=bpy.app.version_string,rawFbx=raw,objects=records,otherObjects=other,totalImportedVertices=sum(x['vertices']for x in records),totalImportedTriangles=sum(x['triangles']for x in records))
(p/'actual-topology-inventory.json').write_text(json.dumps(out,indent=2));(p/'private-inspection-arrays.json').write_text(json.dumps(mesh_export,separators=(',',':')));print('TOTAL',out['totalImportedVertices'],out['totalImportedTriangles'],'raw',raw,flush=True)
