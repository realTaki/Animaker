"""Neutral glTF authored rest-space geometry. Callers specify the binding and
semantic region; no role names, units, UV conventions or implicit transforms.
Not a current-pose skinning sampler. Matrices use column-vector transforms."""
from pathlib import Path
import json,struct
import numpy as np

def mesh_triangles(path, *, node, primitive_ids, keep_face, node_to_fit):
 data=Path(path).read_bytes()
 if data[:4]!=b'glTF' or struct.unpack_from('<I',data,4)[0]!=2:raise ValueError('Expected a binary glTF 2 asset.')
 n=struct.unpack_from('<I',data,12)[0];j=json.loads(data[20:20+n]);buf=data[28+n:]
 matches=[o for o in j['nodes'] if o.get('name')==node] if isinstance(node,str) else [j['nodes'][node]]
 if len(matches)!=1:raise ValueError('Ambiguous or absent binding; specify a numeric glTF node index.')
 parts=j['meshes'][matches[0]['mesh']]['primitives'];M=np.asarray(node_to_fit,float)
 if M.shape!=(4,4) or not np.all(np.isfinite(M)) or not np.allclose(M[3],[0,0,0,1]):raise ValueError('Require an explicit finite affine local-to-fit transform')
 def a(i):
  q=j['accessors'][i]
  if 'sparse' in q or 'bufferView' not in q:raise ValueError('Expand sparse accessors before fitting')
  v=j['bufferViews'][q['bufferView']]
  if v.get('buffer',0)!=0:raise ValueError('Expected a single embedded GLB buffer')
  t={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[q['type']]
  dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1',5122:'<i2',5120:'i1'}[q['componentType']])
  arr=np.ndarray((q['count'],t),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+q.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*t),dt.itemsize))
  if q.get('normalized') and dt.kind in 'ui':return np.maximum(-1,arr.astype(float)/np.iinfo(dt).max)
  return arr
 rows=[]
 for k in primitive_ids if primitive_ids is not None else range(len(parts)):
  m=parts[k]
  if m.get('mode',4)!=4:raise ValueError('Fit binding includes a non-triangle primitive.')
  attrs={name:a(v) for name,v in m['attributes'].items()};p=attrs['POSITION']
  tri=a(m['indices']).reshape(-1,3) if 'indices' in m else np.arange(len(p)).reshape(-1,3)
  if keep_face is not None:
   flag=np.asarray(keep_face(k,attrs,tri))
   if flag.dtype!=bool or flag.shape!=(len(tri),):raise ValueError('Semantic mask must be one boolean per triangle.')
   tri=tri[flag]
  rows.append((p.astype(float)@M[:3,:3].T+M[:3,3])[tri])
 if not rows or not sum(map(len,rows)):raise ValueError('Empty head surface for binding')
 return np.concatenate(rows,axis=0)
