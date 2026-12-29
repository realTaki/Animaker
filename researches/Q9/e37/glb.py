"""Exact ordinary single-buffer glTF v2 accessors/serialization for qualified real sources."""
import struct,json,hashlib
from pathlib import Path
import numpy as np
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
TYPE={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
WIDTH={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT2':4,'MAT3':9,'MAT4':16}
SOURCE={'Willow':{'path':'${ANIMAKE_PRIOR_PERIODIC_STUDY}/candidate-native.glb','sha256':'cd1b03348927b28fbdb6df03aed0ea5274cd9c11c0d1e9fa23cdb1a76ffb02c0'},'Pilot':{'path':'${ANIMAKE_PILOT_NATIVE_QA_ROOT}/study/baseline.glb','sha256':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'}}
class GLB:
 def __init__(self,p):
  self.path=Path(p);a=self.path.read_bytes();assert len(a)==struct.unpack_from('<I',a,8)[0] and a[:8]==b'glTF\x02\0\0\0'
  n,t=struct.unpack_from('<II',a,12);assert t==0x4e4f534a
  self.doc=json.loads(a[20:20+n]);m,k=struct.unpack_from('<II',a,20+n);assert k==0x004e4942 and 28+n+m==len(a)
  self.buf=a[28+n:];d=self.doc
  assert len(d['buffers'])==1 and d['buffers'][0].get('uri')is None and 0<=len(self.buf)-d['buffers'][0]['byteLength']<=3
  assert set(d.get('extensionsUsed',[]))<= {'KHR_materials_unlit'} and not d.get('extensionsRequired')
  assert all('sparse'not in x and x['bufferView'] is not None for x in d['accessors'])
  assert all(x.get('buffer')==0 and not x.get('extensions')for x in d['bufferViews'])
  assert all('bufferView'in x and 'uri'not in x for x in d.get('images',[]))
 def view(self,i):
  b=self.doc['bufferViews'][i];o=b.get('byteOffset',0);n=b['byteLength'];assert o>=0 and o+n<=len(self.buf);return self.buf[o:o+n]
 def array(self,i):
  a=self.doc['accessors'][i];v=self.doc['bufferViews'][a['bufferView']];t=np.dtype(TYPE[a['componentType']]);n=WIDTH[a['type']];stride=v.get('byteStride',n*t.itemsize);off=a.get('byteOffset',0);assert off>=0 and off+(a['count']-1)*stride+n*t.itemsize<=v['byteLength']
  return np.ndarray((a['count'],n),dtype=t,buffer=self.buf,offset=v.get('byteOffset',0)+off,strides=(stride,t.itemsize)).copy()
 def rawsig(self,i):
  a=self.doc['accessors'][i];v={k:x for k,x in a.items()if k not in {'bufferView','byteOffset'}}
  return {'descriptor':v,'dataSHA256':hashlib.sha256(self.array(i).tobytes()).hexdigest()}
def refs(d):
 """All standard accessor references of the qualified schema. No unknown extension paths."""
 for m in d['meshes']:
  for p in m['primitives']:
   assert not p.get('extensions')
   if 'indices'in p:yield p,'indices'
   for k in p['attributes']:yield p['attributes'],k
   for t in p.get('targets',[]):
    for k in t:yield t,k
 for x in d.get('animations',[]):
  for s in x['samplers']:
   for k in ['input','output']:yield s,k
 for s in d['skins']:yield s,'inverseBindMatrices'
def write(p,d,buf):
 d['buffers'][0]['byteLength']=len(buf);j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8');j+=b' ' *((-len(j))%4);buf+=b'\0' *((-len(buf))%4)
 z=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(buf),0x004e4942)+buf
 Path(p).write_bytes(z)
