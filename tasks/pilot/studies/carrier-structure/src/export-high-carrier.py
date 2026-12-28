import numpy as np, json,struct,hashlib,importlib.util
from pathlib import Path
raw=Path('study/baseline.glb').read_bytes();n=struct.unpack_from('<I',raw,12)[0];J=json.loads(raw[20:20+n]);off=20+n+8;B=bytearray(raw[off:]);old=bytes(B)
r=json.loads(Path('study/high-carrier-export-arrays.json').read_text())
def read(i):
 a=J['accessors'][i];v=J['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);w={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 return np.ndarray((a['count'],w),dt,buffer=B,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',w*dt.itemsize),dt.itemsize))
changes={}
def patch(i,new):
 a=read(i);new=np.asarray(new,a.dtype).reshape(a.shape);m=np.any(a!=new,axis=1)
 if not m.any():return
 changes[str(i)]=np.flatnonzero(m).tolist()
 a[:]=new
 if 'min'in J['accessors'][i]:J['accessors'][i]['min']=new.min(0).astype(float).tolist()
 if 'max'in J['accessors'][i]:J['accessors'][i]['max']=new.max(0).astype(float).tolist()
for i,key in [(212,'P'),(213,'N'),(221,'morphP'),(222,'morphN'),(223,'I')]:
 a=read(i);new=np.asarray(r['candidate'][key],a.dtype).reshape(a.shape);base=np.asarray(r['baseline'][key],a.dtype).reshape(a.shape)
 assert np.array_equal(a,base),f'Actual baseline mismatch {i}'
 if i in (221,223):assert np.array_equal(base,new),f'Unexpected {key} changes'
 if i==222:
  support=np.zeros(len(a),bool); I=np.asarray(r['baseline']['I']).reshape(-1,3);pp=np.asarray(r['baseline']['P']).reshape(-1,3);qq=np.asarray(r['candidate']['P']).reshape(-1,3);support[I[np.any(np.any(pp!=qq,axis=1)[I],axis=1)].ravel()]=True
  assert not np.any((base!=new)[~support])
 if i in (212,213,222):patch(i,new)
 print(i,key,'baseline byte exact, changed count',len(changes.get(str(i),[])),flush=True)
P0=np.asarray(r['baseline']['P'],np.float32).reshape(-1,3).astype(float);P=np.asarray(r['candidate']['P'],np.float32).reshape(-1,3).astype(float);I=np.asarray(r['baseline']['I']).reshape(-1,3)
lock=np.load('study/high-carrier-input.npz');assert np.array_equal(P[lock['hard']],P0[lock['hard']]);assert np.array_equal(P[:,:2],P0[:,:2])
# Four stationary thin features carried by exact physical head parent facets.
anchors=json.loads(Path('study/carrier-pigment-anchors.json').read_text());nodes={v['name']:v for v in J['nodes'] if 'mesh'in v};pig={}
dz=P[:,2]-P0[:,2]
for name,rows in anchors.items():
 n=nodes[name];a=J['meshes'][n['mesh']]['primitives'][0];assert not a.get('targets')
 pi=a['attributes']['POSITION'];ni=a['attributes']['NORMAL'];ix=read(a['indices']).reshape(-1,3);orig=read(pi).copy().astype(float);normal=read(ni).copy().astype(float);newp=orig.copy();newn=normal.copy();delta=[];grad=[]
 for k,row in enumerate(rows):
  assert row is not None;j=I[row['face']];w=np.asarray(row['barycentric']);d=float(dz[j]@w);delta.append(d)
  if np.max(abs(dz[j]))==0:continue
  newp[k,2]+=d
  M=P0[j[1:],:2]-P0[j[0],:2];g=np.linalg.solve(M,dz[j[1:]]-dz[j[0]])
  nn=normal[k].copy();nn[:2]-=g*nn[2];newn[k]=nn/np.linalg.norm(nn);grad.append(g.tolist())
 p32=newp.astype(np.float32);n32=newn.astype(np.float32)
 offErr=[abs((float(p32[k,2])-float(P[I[row['face']],2]@row['barycentric']))-row['offsetZ'])for k,row in enumerate(rows)]
 t0=orig[ix];t1=p32[ix];N0=np.cross(t0[:,1]-t0[:,0],t0[:,2]-t0[:,0]);N1=np.cross(t1[:,1]-t1[:,0],t1[:,2]-t1[:,0]);mag0=np.linalg.norm(N0,axis=1);mag1=np.linalg.norm(N1,axis=1);valid=(mag0>1e-14)&(mag1>1e-14);dot=np.sum(N0[valid]*N1[valid],1)/mag0[valid]/mag1[valid]
 pig[name]=dict(count=len(rows),actualMaxOffsetErrorMM=float(max(offErr)*1000),moved=int(np.any(p32!=orig.astype(np.float32),axis=1).sum()),maxShiftMm=float(max(abs(np.asarray(delta)))*1000),minPhysicalNormalDot=float(np.min(dot)) if len(dot) else None,priorDegenerate=int(sum(mag0<=1e-14)),newDegenerate=int(sum(mag1<=1e-14)),addedDegenerate=int(sum((mag0>1e-14)&(mag1<=1e-14))))
 patch(pi,p32);patch(ni,n32)
 print(name,pig[name],flush=True)
j=json.dumps(J,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);b=bytes(B)
out=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b
Path('study/high-carrier.glb').write_bytes(out);sha=hashlib.sha256(out).hexdigest()
Path('study/high-carrier-export-receipt.json').write_text(json.dumps(dict(sha256=sha,onlyChangedAccessors=changes,actualHardHighPointCount=int(lock['hard'].sum()),exactInnerRingCount=int(len(lock['ring'])),unchangedPositionMorph=True,pigment=pig),indent=2))
print('actual GLB SHA',sha)
