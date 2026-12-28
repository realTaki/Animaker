"""Exact GLB readback and append-only head replacement, preserves original all other channels."""
import json,struct,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PROTOCOL=json.load(open(ROOT/'protocol.json'))
EXPECTED='e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):
 raw=Path(p).read_bytes();magic,v,length,l,k=struct.unpack_from('<4sIIII',raw);assert (magic,v,length,k)==(b'glTF',2,len(raw),0x4e4f534a)
 j=json.loads(raw[20:20+l]);bl,bt=struct.unpack_from('<II',raw,20+l);assert bt==0x004e4942
 return j,raw[28+l:28+l+bl]
def acc(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];assert 'sparse' not in a and v.get('buffer',0)==0
 t=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 return np.ndarray((a['count'],n),dtype=t,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*t.itemsize),t.itemsize)).copy()
def head(j,b):
 idx,= [i for i,n in enumerate(j['nodes']) if n.get('extras',{}).get('role')=='editable.head'];node=j['nodes'][idx];m=j['meshes'][node['mesh']];pr,=m['primitives'];assert m['extras']['targetNames']==['Lips_part']
 return node,pr,{k:acc(j,b,v) for k,v in pr['attributes'].items()},acc(j,b,pr['indices']).reshape(-1,3),{k:acc(j,b,v) for k,v in pr['targets'][0].items()}
def cat_index(c):
 faces=c['faces'];edges={};N=len(c['vertices'])
 key=lambda a,b:tuple(sorted((a,b)))
 for f in faces:
  assert len(f)==4
  for a,b in zip(f,f[1:]+f[:1]):
   k=key(a,b)
   if k not in edges:edges[k]=len(edges)
 C=N+len(edges);T=[]
 for j,f in enumerate(faces):
  for i,a in enumerate(f):
   b=f[(i+1)%4];d=f[(i-1)%4];e=N+edges[key(a,b)];q=N+edges[key(d,a)];T.extend([(a,e,C+j),(a,C+j,q)])
 loops={name:[[v for i,a in enumerate(r) for v in [a,N+edges[key(a,r[(i+1)%len(r)])]]] for r in rs] for name,rs in c['loops'].items()}
 return np.asarray(T,int),loops
def export(src,dest,attrs,F,targets,extras):
 j,b=read(src);node,pr,A,FI,T=head(j,b)
 def add(x,target,kind,ctype=None):
  nonlocal b
  x=np.ascontiguousarray(x)
  while len(b)%4:b+=b'\0'
  off=len(b);b+=x.tobytes();v=dict(buffer=0,byteOffset=off,byteLength=x.nbytes,target=target);j['bufferViews'].append(v)
  ctype=ctype or {np.dtype('uint8'):5121,np.dtype('uint16'):5123,np.dtype('uint32'):5125,np.dtype('float32'):5126}[x.dtype]
  a=dict(bufferView=len(j['bufferViews'])-1,componentType=ctype,count=len(x),type=kind)
  if kind=='VEC3' and target==34962:
   a['min']=x.min(0).tolist();a['max']=x.max(0).tolist()
  j['accessors'].append(a);return len(j['accessors'])-1
 kind={1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4'}
 for k,x in attrs.items():pr['attributes'][k]=add(x,34962,kind[x.shape[1]])
 pr['indices']=add(np.asarray(F,dtype='<u2').reshape(-1,1),34963,'SCALAR')
 pr['targets']=[{k:add(x,34962,kind[x.shape[1]]) for k,x in targets.items()}];pr['extras']=extras
 while len(b)%4:b+=b'\0'
 j['buffers'][0]['byteLength']=len(b)
 raw=json.dumps(j,separators=(',',':'),allow_nan=False).encode();raw+=b' '*((-len(raw))%4)
 Path(dest).write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(raw)+8+len(b))+struct.pack('<II',len(raw),0x4e4f534a)+raw+struct.pack('<II',len(b),0x004e4942)+b)
def extract(src,cage,out):
 assert sha(src)==EXPECTED and sha(cage)==PROTOCOL['cage_sha256'];j,b=read(src);node,pr,A,F,T=head(j,b);c=json.load(open(cage));want,loops=cat_index(c)
 assert np.array_equal(want,F) and loops==pr['extras']['realMeshEdgeLoops'] and c['loops']==pr['extras']['controlLandmarkLoops']
 assert len(A['POSITION'])==8954 and len(F)==17904 and len(c['vertices'])==2240 and len(c['faces'])==2238
 low=np.asarray([(f[0],f[1],f[2]) if k==0 else (f[0],f[2],f[3]) for f in c['faces'] for k in range(2)],int)
 assert len(low)==4476
 out.mkdir(exist_ok=False);np.savez_compressed(out/'source-private.npz',P=A['POSITION'],I=F,lowI=low,**{f'attr_{k}':v for k,v in A.items()},**{f'morph_{k}':v for k,v in T.items()})
 d={'sourceSHA256':sha(src),'cageSHA256':sha(cage),'P_sha':hasharr(A['POSITION']),'I_sha':hasharr(F),'morphPOSITION_sha':hasharr(T['POSITION']),'originalTopologyExact':True,'originalSemanticLoopsExact':True,'sourceV':len(A['POSITION']),'sourceT':len(F),'cageV':len(c['vertices']),'cageQ':len(c['faces']),'rings':{k:len(v) for k,v in loops.items()},'attributes':{k:hasharr(v) for k,v in A.items()},'morph':{k:hasharr(v) for k,v in T.items()},'sourceJointUnique':np.unique(A['JOINTS_0'],axis=0).tolist(),'sourceWeightUnique':np.unique(A['WEIGHTS_0'],axis=0).tolist(),'sourceAnimations':len(j['animations']),'sourceSkins':len(j['skins'])}
 (out/'source-receipt.json').write_text(json.dumps(d,indent=2));print(d)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--cage',type=Path,required=True);a=p.parse_args();extract(a.source,a.cage,ROOT/'source')
