import bpy,json,hashlib,os
from pathlib import Path
from collections import defaultdict,Counter
from mathutils import Vector
import numpy as np
p=Path(os.environ['ANIMAKER_BARBARA_PREPARE_DIR']).resolve();src=Path(os.environ['ANIMAKER_BARBARA_FBX']).resolve()
if hashlib.sha256(src.read_bytes()).hexdigest()!='27d225483af9bf96186000e7f12e8dee76efae73c4b833faeb1c322adf2e0e98':raise ValueError('Exact authorized source model required')
p.mkdir(parents=True,exist_ok=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(src),use_custom_normals=True,use_anim=False,use_image_search=False)
def components(P,I,ids):
 _,inv=np.unique(P,axis=0,return_inverse=True);F=inv[I[ids]];ad=defaultdict(set)
 for tri in F:
  for i,j in zip(tri,np.roll(tri,-1)):ad[int(i)].add(int(j));ad[int(j)].add(int(i))
 seen=set();C=[]
 for i in ad:
  if i in seen:continue
  todo=[i];seen.add(i);q=[]
  while todo:
   v=todo.pop();q.append(v)
   for k in ad[v]:
    if k not in seen:todo.append(k);seen.add(k)
  tri=ids[np.isin(F[:,0],q)];v=P[np.unique(I[tri])];C.append(dict(V_welded=len(q),T=len(tri),bbox=[v.min(0).tolist(),v.max(0).tolist()],triangle_indices=tri.tolist()))
 return sorted(C,key=lambda x:-x['V_welded'])
inv=[];arrays=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH':continue
 m=o.data;m.calc_loop_triangles();P=np.array([list(o.matrix_world@v.co) for v in m.vertices]);I=np.array([list(t.vertices)for t in m.loop_triangles],np.int32);mat=np.array([t.material_index for t in m.loop_triangles]);names=[s.material.name if s.material else None for s in o.material_slots]
 T=o.matrix_world.to_3x3().inverted_safe().transposed();N=np.array([[list((T@m.corner_normals[l].vector).normalized())for l in t.loops]for t in m.loop_triangles])
 groups=[]
 for slot in np.unique(mat):
  ids=np.flatnonzero(mat==slot);C=components(P,I,ids);groups.append(dict(slot=int(slot),name=names[slot] if slot<len(names) else None,T=len(ids),components=C))
 r=dict(name=o.name,V=len(P),T=len(I),bbox=[P.min(0).tolist(),P.max(0).tolist()],groups=groups)
 inv.append(r);arrays.append(dict(name=o.name,P=P.tolist(),I=I.tolist(),N=N.tolist(),mat=mat.tolist(),material_names=names))
 print(o.name,'V/T',len(P),len(I),'bbox',r['bbox'],flush=True)
 for g in groups:
  print('slot',g['slot'],g['name'],g['T'],'components',[(x['T'],[list(map(lambda v:round(v,3),z))for z in x['bbox']])for x in g['components'][:18]],flush=True)
receipt=dict(scope='Private authorized HJT Barbara Default 10000014 technical inspection, original publisher geometry retained locally, no asset redistribution or training. Native import, no textures/material data downloaded.',source_url='https://hjtstudio.com/gi/10000014',attribution='https://hjtstudio.com/sources',sha256=hashlib.sha256(src.read_bytes()).hexdigest(),bytes=src.stat().st_size,blender=bpy.app.version_string,objects=inv)
(p/'private-geometry-arrays.json').write_text(json.dumps(arrays,separators=(',',':')));(p/'private-component-receipt.json').write_text(json.dumps(receipt,indent=2))
