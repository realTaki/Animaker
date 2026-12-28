import json,struct,pathlib,sys,numpy as np,hashlib
from collections import Counter
def read_glb(path):
 p=pathlib.Path(path); b=p.read_bytes()
 assert b[:4]==b'glTF'
 _,version,n=struct.unpack_from('<4sII',b);assert version==2 and n==len(b)
 i=12; chunks={}
 while i<len(b):
  n,t=struct.unpack_from('<I4s',b,i);i+=8;chunks[t]=b[i:i+n];i+=n
 return json.loads(chunks[b'JSON']),chunks[b'BIN\0']
def accessor(g,b,i):
 a=g['accessors'][i];assert 'sparse' not in a
 v=g['bufferViews'][a['bufferView']]
 d=np.dtype({5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
 k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 off=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',d.itemsize*k)
 x=np.ndarray(shape=(a['count'],k),buffer=b,offset=off,strides=(stride,d.itemsize),dtype=d).copy()
 return x.reshape(-1) if k==1 else x
def transform(g):
 parents={}
 for i,n in enumerate(g['nodes']):
  for c in n.get('children',[]):parents[c]=i
 def local(n):
  if 'matrix' in n:return np.array(n['matrix']).reshape((4,4),order='F')
  x,y,z,w=n.get('rotation',[0,0,0,1]);R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
  T=np.eye(4);T[:3,:3]=R@np.diag(n.get('scale',[1,1,1]));T[:3,3]=n.get('translation',[0,0,0]);return T
 M={}
 def calc(i):
  if i not in M:
   l=local(g['nodes'][i]);M[i]=calc(parents[i])@l if i in parents else l
  return M[i]
 return {i:calc(i) for i in range(len(g['nodes']))}
def extract(path):
 g,b=read_glb(path); M=transform(g)
 mats=[m.get('name',f'mat{i}') for i,m in enumerate(g.get('materials',[]))]
 result=[]
 for i,n in enumerate(g['nodes']):
  if 'mesh' not in n:continue
  mesh=g['meshes'][n['mesh']]
  for j,pr in enumerate(mesh['primitives']):
   assert pr.get('mode',4)==4
   P=accessor(g,b,pr['attributes']['POSITION']).astype(float)
   I=accessor(g,b,pr['indices']).reshape(-1,3).astype(int)
   N=accessor(g,b,pr['attributes']['NORMAL']).astype(float) if 'NORMAL' in pr['attributes'] else None
   m=M[i]
   # Evaluate actual neutral skin if accessor bind/weights are available, otherwise node transform.
   if 'skin' in n and 'JOINTS_0' in pr['attributes'] and 'WEIGHTS_0' in pr['attributes']:
    s=g['skins'][n['skin']]
    ib=accessor(g,b,s['inverseBindMatrices']).reshape((-1,4,4)).transpose((0,2,1))
    jmat=np.asarray([M[q] for q in s['joints']])@ib
    J=accessor(g,b,pr['attributes']['JOINTS_0']).astype(int); WW=accessor(g,b,pr['attributes']['WEIGHTS_0']).astype(float)
    if g['accessors'][pr['attributes']['WEIGHTS_0']].get('normalized',False):
     WW/=np.iinfo(accessor(g,b,pr['attributes']['WEIGHTS_0']).dtype).max
    S=np.sum(jmat[J]*WW[:,:,None,None],axis=1)
    pos=np.einsum('nij,nj->ni',S,np.c_[P,np.ones(len(P))])[:,:3]
    nn=np.einsum('nij,nj->ni',S[:,:3,:3],N) if N is not None else None
    # Source mesh rest location vs skin evaluated; report mismatch, not change geometry silently.
    nodep=P@m[:3,:3].T+m[:3,3]; skin_delta=float(np.max(np.linalg.norm(pos-nodep,axis=1)))
   else:
    pos=P@m[:3,:3].T+m[:3,3];nn=N@np.linalg.inv(m[:3,:3]) if N is not None else None;skin_delta=None
   result.append(dict(id=f'{i}/{j}',node=n.get('name',str(i)),mesh=mesh.get('name',''),material=mats[pr['material']] if 'material' in pr else '',P=pos,sourceP=P,I=I,N=nn,morphs=len(pr.get('targets',[])),targetNames=mesh.get('extras',{}).get('targetNames',[]),skinDelta=skin_delta))
 meta=g.get('extensions',{}).get('VRMC_vrm',{}).get('meta',g.get('extensions',{}).get('VRM',{}).get('meta',{}))
 report={'path':str(path),'sha256':hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),'meta':meta,'meshPrimitives':[{'id':r['id'],'node':r['node'],'mesh':r['mesh'],'material':r['material'],'V':len(r['P']),'T':len(r['I']),'min':r['P'].min(0).tolist(),'max':r['P'].max(0).tolist(),'morphs':r['morphs'],'skinDeltaMaxM':r['skinDelta']} for r in result]}
 return result,report
if __name__=='__main__':
 for x in sys.argv[1:]:
  _,r=extract(x);print(json.dumps(r,indent=2))
