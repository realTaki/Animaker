"""Compare original R34 release asset with expression-only candidate.
Read actual uncompressed accessor bytes; vertex shapes, normals, indexing,
UVs, skin weights and all previously existing animation samplers must be
identical outside the explicitly replaced head and mouth nodes.
"""
from pathlib import Path
import struct,json,sys,numpy as np
def load(path):
 raw=Path(path).read_bytes();magic,ver,length=struct.unpack_from('<4sII',raw);assert (magic,ver,length)==(b'glTF',2,len(raw))
 n,typ=struct.unpack_from('<II',raw,12);assert typ==0x4e4f534a
 g=json.loads(raw[20:20+n]);m,t=struct.unpack_from('<II',raw,20+n);assert t==0x004e4942 and m==len(raw)-(28+n)
 b=raw[28+n:];types={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16};dtypes={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}
 def read(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];assert 'sparse' not in a and v.get('buffer',0)==0
  n=types[a['type']];dt=np.dtype(dtypes[a['componentType']]);x=np.ndarray((a['count'],n),dt,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*dt.itemsize),dt.itemsize)).copy()
  return (x.shape,x.dtype.str,x.tobytes())
 meshes={}
 for node in g['nodes']:
  if 'mesh' not in node:continue
  m=g['meshes'][node['mesh']];assert len(m['primitives'])==1
  p=m['primitives'][0];item={k:read(v) for k,v in p['attributes'].items()};item['INDICES']=read(p['indices']);meshes[node['name']]=item
 animations={}
 for a in g.get('animations',[]):
  records={}
  for c in a['channels']:
   s=a['samplers'][c['sampler']];target=c['target'];name=g['nodes'][target['node']]['name'];key=(name,target['path']);assert key not in records
   records[key]=(s.get('interpolation','LINEAR'),read(s['input']),read(s['output']))
  animations[a['name']]=records
 return meshes,animations
a,aa=load(sys.argv[1]);b,bb=load(sys.argv[2]);common=set(a)&set(b);changed={}
for name in sorted(common):
 if a[name].keys()!=b[name].keys():changed[name]=['ATTRIBUTES'];continue
 delta=[k for k in a[name] if a[name][k]!=b[name][k]]
 if delta:changed[name]=delta
assert set(changed)=={'Explicit low polygon head'},changed
assert set(a)-set(b)=={'Small smiling mouth'}
assert set(b)-set(a)=={'Mouth inner lip rim','Mouth pink cavity','Mouth upper tooth band'}
assert set(bb)-set(aa)=={'Joyful smile'} and set(aa)<=set(bb)
assert all(aa[k]==bb[k] for k in aa),'Previous skeletal animation changed'
print(dict(unchangedExistingMeshes=len(common)-len(changed),changedMeshes=changed,added=sorted(set(b)-set(a)),removed=sorted(set(a)-set(b)),originalAnimationClipsByteExact=list(aa)))
