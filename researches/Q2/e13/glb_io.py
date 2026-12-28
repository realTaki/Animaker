"""Small standard GLB decode/append preserving original bin views; skin evaluated
in actual rest world. Morph accessor append follows original Q4/e2 GLB pattern."""
import json,struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
class GLB:
 def __init__(self,p):
  b=Path(p).read_bytes();l=struct.unpack_from('<I',b,12)[0];self.j=json.loads(b[20:20+l]);self.b=bytearray(b[28+l:]);self.old=len(self.b);self.parent={v:i for i,n in enumerate(self.j['nodes']) for v in n.get('children',[])};self.cache={}
 def arr(self,k):
  a=self.j['accessors'][k];v=self.j['bufferViews'][a['bufferView']];d=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1',5122:'<i2',5120:'i1'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
  return np.ndarray((a['count'],n),d,buffer=self.b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*d.itemsize),d.itemsize)).copy()
 def prim(self,i):return self.j['meshes'][self.j['nodes'][i]['mesh']]['primitives'][0]
 def M(self,i):
  if i in self.cache:return self.cache[i]
  n=self.j['nodes'][i]
  if 'matrix' in n:m=np.array(n['matrix']).reshape(4,4).T
  else:
   m=np.eye(4);m[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0])
  if i in self.parent:m=self.M(self.parent[i])@m
  self.cache[i]=m;return m
 def world(self,i,v=None):
  p=self.prim(i);a=p['attributes'];v=self.arr(a['POSITION']).astype(float) if v is None else np.asarray(v,float)
  h=np.column_stack([v,np.ones(len(v))]);n=self.j['nodes'][i]
  if 'skin' not in n:return (h@self.M(i).T)[:,:3]
  s=self.j['skins'][n['skin']];inv=self.arr(s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);Ms=np.array([self.M(k) for k in s['joints']])@inv
  jj=self.arr(a['JOINTS_0']).astype(int);w=self.arr(a['WEIGHTS_0']).astype(float)
  if self.j['accessors'][a['WEIGHTS_0']].get('normalized'):w/=np.iinfo(self.arr(a['WEIGHTS_0']).dtype).max
  return np.sum(np.einsum('vkij,vj->vki',Ms[jj],h)*w[:,:,None],axis=1)[:,:3]
 def local(self,i,v):return (np.column_stack([v,np.ones(len(v))])@np.linalg.inv(self.M(i)).T)[:,:3]
 def faces(self,i):return self.arr(self.prim(i)['indices']).reshape(-1,3).astype(int)
 def add(self,a,kind,target=None):
  a=np.ascontiguousarray(a,dtype='<f4');self.b.extend(b'\0'*(-len(self.b)%4));off=len(self.b);self.b.extend(a.tobytes());v={'buffer':0,'byteOffset':off,'byteLength':a.nbytes}
  if target:v['target']=target
  self.j['bufferViews'].append(v);x={'bufferView':len(self.j['bufferViews'])-1,'componentType':5126,'count':len(a),'type':kind,'min':a.reshape(len(a),-1).min(0).tolist(),'max':a.reshape(len(a),-1).max(0).tolist()};self.j['accessors'].append(x);return len(self.j['accessors'])-1
 def write(self,path):
  self.b.extend(b'\0'*(-len(self.b)%4));self.j['buffers'][0]['byteLength']=len(self.b);j=json.dumps(self.j,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
  Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(self.b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(self.b),0x004e4942)+self.b)
