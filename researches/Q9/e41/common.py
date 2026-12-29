"""Exact standard ordinary GLB chunk and raw accessor reader for this source schema."""
from pathlib import Path
import numpy as np,json,struct,hashlib
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
S={'Pilot':C/'dist/pilot/anime-pilot-quad.glb','Willow':C/'dist/willow/willow-wardrobe.glb'}
TYPE={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
WIDTH={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT2':4,'MAT3':9,'MAT4':16}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sha_bytes=lambda b:hashlib.sha256(b).hexdigest()
def read(p):
 b=p.read_bytes();assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b));n,k=struct.unpack_from('<II',b,12);assert k==0x4e4f534a
 j=json.loads(b[20:20+n]);q,k=struct.unpack_from('<II',b,20+n);assert k==0x004e4942 and 28+n+q==len(b);return j,b[28+n:28+n+q]
def packed(j,b,i):
 v=j['bufferViews'][i];a=v.get('byteOffset',0);return b[a:a+v['byteLength']]
def raw_view(j,b,index,dtype,n,w,off=0):
 v=j['bufferViews'][index];assert v.get('buffer',0)==0;d=np.dtype(dtype);stride=v.get('byteStride',w*d.itemsize);start=v.get('byteOffset',0)+off;assert off+(n-1)*stride+w*d.itemsize<=v['byteLength'] if n else off<=v['byteLength']
 return np.ndarray((n,w),dtype=d,buffer=b,offset=start,strides=(stride,d.itemsize)).copy()
def raw_accessor(j,b,i):
 a=j['accessors'][i];dtype=TYPE[a['componentType']];w=WIDTH[a['type']];n=a['count']
 # Original native arrays supported only scalar/vector and Float32 MAT4 or other naturally aligned matrix.
 if a['type'] in ('MAT2','MAT3') and np.dtype(dtype).itemsize<4:raise ValueError('matrix column padding unqualified')
 z=raw_view(j,b,a['bufferView'],dtype,n,w,a.get('byteOffset',0))if 'bufferView'in a else np.zeros((n,w),dtype)
 if 'sparse'in a:
  s=a['sparse'];k=s['count'];assert 0<k<=n
  q=s['indices'];r=s['values'];ids=raw_view(j,b,q['bufferView'],TYPE[q['componentType']],k,1,q.get('byteOffset',0)).ravel().astype(np.int64);v=raw_view(j,b,r['bufferView'],dtype,k,w,r.get('byteOffset',0))
  assert ids.min()>=0 and ids.max()<n and np.all(np.diff(ids)>0)
  z[ids]=v
 return np.ascontiguousarray(z)
def refs(x,path=()):
 if isinstance(x,dict):
  for k,v in x.items():
   if k=='bufferView':yield path+(k,),v
   else:yield from refs(v,path+(k,))
 elif isinstance(x,list):
  for i,v in enumerate(x):yield from refs(v,path+(i,))
def remap(x,m):
 if isinstance(x,dict):
  for k,v in x.items():
   if k=='bufferView':x[k]=int(m[v])
   else:remap(v,m)
 elif isinstance(x,list):
  for v in x:remap(v,m)
def write(p,j,b):
 bb=bytes(b);j['buffers'][0]['byteLength']=len(bb);doc=json.dumps(j,separators=(',',':'),ensure_ascii=True).encode();doc+=b' '*((-len(doc))%4);bb+=b'\0'*((-len(bb))%4);p.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(doc)+8+len(bb))+struct.pack('<II',len(doc),0x4e4f534a)+doc+struct.pack('<II',len(bb),0x004e4942)+bb)
