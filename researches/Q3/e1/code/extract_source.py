"""Blender source adapter for the original actual Keqing/Ayaka FBX hair extraction.

Run with Blender 4.3.2: blender -b -t 2 --python extract_source.py -- SOURCE_FBX OUTPUT_DIRECTORY ASSET
Output is private and must stay outside the repository.
"""
import bpy,json,numpy as np,sys
from pathlib import Path
a=sys.argv[sys.argv.index('--')+1:];assert len(a)==3
P,D,asset=Path(a[0]),Path(a[1]),a[2];assert asset in ('keqing','ayaka') and P.is_file() and D.is_dir()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(P),use_anim=False,use_image_search=False,use_custom_normals=True)
parts=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH':continue
 m=o.data;m.calc_loop_triangles();V=np.array([tuple(o.matrix_world@q.co)for q in m.vertices],np.float64);F=np.array([tuple(t.vertices)for t in m.loop_triangles],int);M=np.array([t.material_index for t in m.loop_triangles])
 mat=[v.name if v else ''for v in m.materials];hair=np.array(['_Mat_Hair'in mat[i]for i in M]);N=o.matrix_world.to_3x3().inverted().transposed()
 if np.any(hair):
  idx=np.nonzero(hair)[0];f=F[idx];ids=np.unique(f);loc=np.full(len(V),-1);loc[ids]=np.arange(len(ids));cn=np.array([[tuple((N@m.corner_normals[i].vector).normalized())for i in m.loop_triangles[k].loops]for k in idx]);parts.append(dict(name=o.name+' / actual hair material',V=V[ids].tolist(),F=loc[f].tolist(),rawIndices=ids.tolist(),cornerNormals=cn.tolist()))
 if o.name in ['Face','Face_Eye','Brow','EyeStar']:parts.append(dict(name=o.name,V=V.tolist(),F=F.tolist()))
 if o.name=='Body':
  threshold=.75 if asset=='ayaka' else 1.
  eligible=(~hair)&(V[F][:,:,2].max(1)>threshold)
  f=F[eligible];ids=np.unique(f);loc=np.full(len(V),-1);loc[ids]=np.arange(len(ids));parts.append(dict(name='Upper body context (actual subset)',V=V[ids].tolist(),F=loc[f].tolist()))
# Blender scene object iteration order can vary across fresh runs. Preserve each
# original extraction's observed part order; per-part actual arrays remain untouched.
expected_orders={
 'keqing':['Face','Brow','Body / actual hair material','Upper body context (actual subset)','Face_Eye','EyeStar'],
 'ayaka':['Brow','Face','Face_Eye','Body / actual hair material','Upper body context (actual subset)','EyeStar']}
by_name={p['name']:p for p in parts};assert set(by_name)==set(expected_orders[asset]) and len(by_name)==len(parts)
parts=[by_name[n] for n in expected_orders[asset]]
(D/'private-geometry.json').write_text(json.dumps(parts,separators=(',',':')))
print('Private source topology extraction:',[(p['name'],len(p['V']),len(p['F']))for p in parts])
