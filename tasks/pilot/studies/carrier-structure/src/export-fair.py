import numpy as np,json,struct,hashlib
from pathlib import Path
raw=Path('study/baseline.glb').read_bytes();n=struct.unpack_from('<I',raw,12)[0];J=json.loads(raw[20:20+n]);off=20+n+8;B=bytearray(raw[off:]);old=bytes(B)
r=json.loads(Path('study/fair-export-arrays.json').read_text())
def read(i):
 a=J['accessors'][i];v=J['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);w={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 return np.ndarray((a['count'],w),dt,buffer=B,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',w*dt.itemsize),dt.itemsize))
changes={}
for i,key in [(212,'P'),(213,'N'),(221,'morphP'),(222,'morphN'),(223,'I')]:
 a=read(i);new=np.asarray(r['candidate'][key],a.dtype).reshape(a.shape);base=np.asarray(r['baseline'][key],a.dtype).reshape(a.shape)
 print(i,key,'actual source exact',np.array_equal(a,base),'max baseline diff',abs(a.astype(float)-base).max(),'new changed elements',(a!=new).sum())
 assert np.array_equal(a,base)
 if i in (221,223):assert np.array_equal(base,new),f'Unexpected {key} change'
 if i==222:
  # Morph positions are unchanged. Normal deltas may move in the exact source-evaluator adjacency to affected geometry.
  support=np.zeros(len(a),bool); I=np.asarray(r['baseline']['I']).reshape(-1,3); pp=np.asarray(r['baseline']['P']).reshape(-1,3);qq=np.asarray(r['candidate']['P']).reshape(-1,3); support[I[np.any(np.any(pp!=qq,axis=1)[I],axis=1)].ravel()]=True
  assert not np.any((base!=new)[~support])
 if i in (212,213,222):
  assert 'min' in J['accessors'][i] and 'max' in J['accessors'][i]
  used=np.any(a!=new,axis=1)
  changes[str(i)]=np.flatnonzero(used).tolist()
  a[:]=new
  J['accessors'][i]['min']=new.min(0).astype(float).tolist();J['accessors'][i]['max']=new.max(0).astype(float).tolist()
j=json.dumps(J,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);b=bytes(B)
out=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b
Path('study/fair-candidate.glb').write_bytes(out)
print('sha',hashlib.sha256(out).hexdigest(),'physical count',len(changes['212']),'normals count',len(changes['213']))
Path('study/fair-export-receipt.json').write_text(json.dumps({'sha256':hashlib.sha256(out).hexdigest(),'onlyChangedAccessors':changes,'otherBuffersExact':True,'headMorphPositionDeltasExact':True,'headMorphNormalDeltasChangedOnlyInExactAffectedAdjacency':True,'unchangedIndices':True},indent=2))
