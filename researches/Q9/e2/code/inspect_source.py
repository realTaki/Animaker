"""Read-only actual native role preflight: raw glTF bone hierarchy, source motion roster and semantic bind support."""
import hashlib,json,struct,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
SRC_SHA='e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(path):
 d=Path(path).read_bytes();assert hashlib.sha256(d).hexdigest()==SRC_SHA;ln=struct.unpack_from('<I',d,12)[0];j=json.loads(d[20:20+ln]);return j,d[28+ln:]
def acc(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);sz={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];x=np.ndarray((a['count'],sz),dtype=dt,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',sz*dt.itemsize),dt.itemsize)).copy();return x
def trs(n):
 if 'matrix' in n:return np.array(n['matrix']).reshape(4,4).T
 m=np.eye(4);m[:3,:3]=R.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0]);return m
def world(j,pose=None):
 parents={c:i for i,n in enumerate(j['nodes']) for c in n.get('children',[])}
 M={}
 def rec(i):
  if i not in M:
   n={**j['nodes'][i],**(pose or {}).get(i,{})};L=trs(n);M[i]=rec(parents[i])@L if i in parents else L
  return M[i]
 return np.asarray([rec(i) for i in range(len(j['nodes']))])
def pose(j,b,a,t):
 d={}
 for c in a['channels']:
  p=c['target']['path'];i=c['target']['node']
  if p not in ('translation','rotation','scale'):continue
  s=a['samplers'][c['sampler']];ts=acc(j,b,s['input']).ravel();vs=acc(j,b,s['output']);assert s.get('interpolation','LINEAR')=='LINEAR'
  if p=='rotation':v=Slerp(ts,R.from_quat(vs))([np.clip(t,ts[0],ts[-1])]).as_quat()[0] if len(ts)>1 else vs[0]
  else:v=np.array([np.interp(t,ts,vs[:,q]) for q in range(vs.shape[1])])
  d.setdefault(i,{})[p]=v
 return world(j,d)
def vec(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def bend(M):
 v=vec(M[86,:3,3]-M[85,:3,3]);w=vec(M[87,:3,3]-M[86,:3,3]);return np.rad2deg(np.arccos(np.clip(v@w,-1,1)))
def geom(j,b,ni):
 n=j['nodes'][ni];p=j['meshes'][n['mesh']]['primitives'][0];A={k:acc(j,b,v) for k,v in p['attributes'].items()};return A,acc(j,b,p['indices']).reshape(-1,3).astype(int),p
def skinmat(j,b,M,ni):
 n=j['nodes'][ni];s=j['skins'][n['skin']];ib=acc(j,b,s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
 return M[s['joints']]@ib
def deform(j,b,M,ni,A):
 K=skinmat(j,b,M,ni)[A['JOINTS_0']];L=np.sum(K*A['WEIGHTS_0'][...,None,None],axis=1);P=A['POSITION'];return np.einsum('nij,nj->ni',L[:,:3,:3],P)+L[:,:3,3],L
def sample_roster(j,b):
 out=[]
 for a in j['animations']:
  c=[c for c in a['channels'] if c['target']=={'node':86,'path':'rotation'}]
  if not c:continue
  ts=acc(j,b,a['samplers'][c[0]['sampler']]['input']).ravel()
  # Elbow bend is angle of the two adjacent segments, invariant to shoulder/parent rotation.
  q=acc(j,b,a['samplers'][c[0]['sampler']]['output']);loc=np.asarray([0,1,0.]);hand=np.asarray(j['nodes'][87]['translation']);upper=vec(np.asarray(j['nodes'][86]['translation']))
  u=R.from_quat(q).apply(vec(hand));angs=np.rad2deg(np.arccos(np.clip(u@upper,-1,1)))
  z=int(np.argmax(angs));y=int(np.argmin(angs));out.append(dict(name=a['name'],keys=len(ts),minDeg=float(angs[y]),maxDeg=float(angs[z]),maxTime=float(ts[z]),minTime=float(ts[y]),minIndex=y,maxIndex=z,angles=angs,times=ts))
 return out
if __name__=='__main__':
 src=Path(sys.argv[1]);j,b=read(src);M=world(j);print('bone joints',M[[85,86,87],:3,3],'rest bend',bend(M))
 for ni in (190,192):
  A,F,p=geom(j,b,ni);P=A['POSITION'].astype(float);U=vec(M[86,:3,3]-M[85,:3,3]);E=M[86,:3,3];t=(P-E)@U;r=np.linalg.norm(P-E-t[:,None]*U,axis=1);skin=j['skins'][j['nodes'][ni]['skin']];ix={n:i for i,n in enumerate(skin['joints'])};support=np.sum(A['WEIGHTS_0']*np.isin(A['JOINTS_0'],[ix[85],ix[86]]),axis=1)
  print('mesh',ni,j['nodes'][ni]['name'],'rest world vs raw max',np.max(np.abs(deform(j,b,M,ni,A)[0]-P)),'local support',[(z,int(((abs(t)<=z)&(r<.12)&(support>.999)).sum())) for z in (.028,.045,.065,.085)],'radial p10/p50/p90',np.quantile(r[(abs(t)<.025)&(support>.999)],[.1,.5,.9]).tolist(),'weight range',A['WEIGHTS_0'].min(),A['WEIGHTS_0'].max())
 for x in sample_roster(j,b):print(x['name'],'keys',x['keys'],'min/max %.2f %.2f'%(x['minDeg'],x['maxDeg']),'max index/time',x['maxIndex'],x['maxTime'])
