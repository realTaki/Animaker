from pathlib import Path
import numpy as np, json, struct, hashlib, sys,time
from scipy.spatial.transform import Rotation
sys.path.insert(0,'base/qa')
from strict_crossing_gate import exact,cross_exact
class Asset:
 def __init__(self,path):
  self.raw=Path(path).read_bytes();n=struct.unpack_from('<I',self.raw,12)[0];self.J=json.loads(self.raw[20:n+20]);self.B=self.raw[n+28:];self.nodes={v['name']:(i,v) for i,v in enumerate(self.J['nodes']) if 'mesh'in v};self.world=[None]*len(self.J['nodes'])
  parent={ch:i for i,a in enumerate(self.J['nodes']) for ch in a.get('children',[])}
  def world(i):
   if self.world[i] is not None:return self.world[i]
   n=self.J['nodes'][i]
   if 'matrix' in n:mat=np.asarray(n['matrix']).reshape(4,4).T
   else:
    mat=np.eye(4);mat[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));mat[:3,3]=n.get('translation',[0,0,0])
   self.world[i]=(world(parent[i])@mat) if i in parent else mat;return self.world[i]
  for i in range(len(self.world)):world(i)
 def arr(self,i):
  a=self.J['accessors'][i];v=self.J['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);w={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
  return np.ndarray((a['count'],w),dt,buffer=self.B,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',w*dt.itemsize),dt.itemsize))
 def meshes(self):
  for name,(i,n) in self.nodes.items():
   prim=self.J['meshes'][n['mesh']]['primitives'][0]; yield name,prim,i,n
 def world_mesh(self,name,morph=0):
  i,n=self.nodes[name];prim=self.J['meshes'][n['mesh']]['primitives'][0];attrs=prim['attributes'];p=self.arr(attrs['POSITION']).astype(float);I=self.arr(prim['indices']).reshape(-1,3).astype(int)
  if morph and prim.get('targets'):p+=morph*self.arr(prim['targets'][0]['POSITION'])
  p4=np.c_[p,np.ones(len(p))]
  if 'skin' in n:
   S=self.J['skins'][n['skin']]; ib=self.arr(S['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);mat=np.array([self.world[k] for k in S['joints']])@ib
   idx=self.arr(attrs['JOINTS_0']).astype(int);w=self.arr(attrs['WEIGHTS_0']).astype(float)
   p=np.einsum('vjik,vk,vj->vi',mat[idx],p4,w)[:,:3]
  else:p=(p4@self.world[i].T)[:,:3]
  return p,I
