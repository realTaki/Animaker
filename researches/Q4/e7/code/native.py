"""Exact original native GLB animation transfer and read-only actual poses. No source asset bundled."""
from pathlib import Path
import hashlib,json,struct,math,copy
import numpy as np
from scipy.spatial.transform import Rotation as R
D=Path(__file__).resolve().parent
P=json.loads((D/'prospective-plan.json').read_text())
T=P['source']['cycleSecondsAuthor']; V=P['source']['metersPerSecondAuthor']; ST=P['source']['phaseStartCycles']; STANCE=P['source']['stanceFraction']
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,obj):Path(f).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def glb(path,expected=None):
 raw=Path(path).read_bytes(); h=hashlib.sha256(raw).hexdigest()
 if expected is not None:assert h==expected,(path,h)
 assert struct.unpack_from('<4sII',raw)==(b'glTF',2,len(raw))
 n,k=struct.unpack_from('<II',raw,12);assert k==0x4e4f534a
 j=json.loads(raw[20:20+n]);m,k=struct.unpack_from('<II',raw,20+n);assert k==0x004e4942
 b=raw[28+n:];assert len(b)==m and len(j['buffers'])==1
 return j,b,h
def acc(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
 assert not a.get('sparse') and v.get('buffer',0)==0
 dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
 c={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 return np.ndarray((a['count'],c),dt,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',c*dt.itemsize),dt.itemsize)).copy()
def names(j):return {n['name']:i for i,n in enumerate(j['nodes']) if 'name'in n}
def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):
 n=norm(x);assert np.min(n)>1e-12
 return x/n[...,None]
def deg(a):return float(np.degrees(a))
def angle(x,y):return deg(np.arccos(np.clip(np.dot(unit(x),unit(y)),-1,1)))
def rotangle(a,b):return deg(R.from_matrix(a.T@b).magnitude())
def bind(j,b):
 s=j['skins'][0];IB=acc(j,b,s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
 return {j['nodes'][i]['name']:np.linalg.inv(x.astype(float)) for i,x in zip(s['joints'],IB)}
def parent(j):return {c:i for i,n in enumerate(j['nodes']) for c in n.get('children',[])}
def anim(j,b,clip):
 a=next(x for x in j['animations'] if x['name']==clip);t=None;chs={}
 for c in a['channels']:
  s=a['samplers'][c['sampler']];assert s.get('interpolation','LINEAR')=='LINEAR'
  tt=acc(j,b,s['input']).ravel();vs=acc(j,b,s['output']);assert len(tt)==len(vs)
  if t is None:t=tt
  else:assert np.array_equal(t,tt)
  k=(c['target']['node'],c['target']['path']);assert k not in chs;chs[k]=vs
 return t,chs
def phase(side,t):
 t=min(float(t),T)
 p=t/T+ST-P['source']['footfallStarts'][side];k=math.floor(p);return p-k,(p-k)/STANCE,k
def weight(u):
 def sm(z):return z**3*(10-15*z+6*z*z)
 if u<=.18 or u>=.54:return 0.
 if u<.25:return sm((u-.18)/.07)
 if u<=.47:return 1.
 return sm((.54-u)/.07)
def swing(a,b):
 a=unit(a);b=unit(b);cross=np.cross(a,b);mag=norm(cross);dot=float(np.clip(a@b,-1,1))
 if mag<1e-12:
  assert dot>0,'Unexpected antiparallel limb'
  return np.eye(3)
 return R.from_rotvec(cross/mag*math.atan2(mag,dot)).as_matrix()
class Scene:
 def __init__(self,j,b):
  self.j=j;self.b=b;self.nm=names(j);self.pa=parent(j);self.order=[];self.local=[]
  def visit(i):
   self.order.append(i)
   for k in j['nodes'][i].get('children',[]):visit(k)
  for i in range(len(j['nodes'])):
   if i not in self.pa:visit(i)
  assert len(set(self.order))==len(j['nodes'])
  self.scale=[]
  for n in j['nodes']:
   if 'matrix'in n:
    L=np.array(n['matrix']).reshape(4,4).T;sc=norm(L[:3,:3].T)
   else:
    L=np.eye(4);sc=np.asarray(n.get('scale',[1,1,1]));L[:3,:3]=R.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()*sc;L[:3,3]=n.get('translation',[0,0,0])
   self.local.append(L);self.scale.append(sc)
  self.local=np.asarray(self.local);self.scale=np.asarray(self.scale);self.meshes={}
 def world(self,chs=None,k=None,t=None,tt=None):
  local=self.local.copy()
  if chs is not None:
   if k is not None: vals={a:v[k] for a,v in chs.items()}
   else:
    assert tt is not None and t is not None
    u=int(np.clip(np.searchsorted(tt,t,side='right')-1,0,len(tt)-2));f=float(np.clip((t-float(tt[u]))/(float(tt[u+1])-float(tt[u])),0,1));vals={}
    for key,v in chs.items():
     a=v[u].astype(float);b=v[u+1].astype(float)
     if key[1]=='rotation':
      a=unit(a);b=unit(b);dot=float(a@b)
      if dot<0:b=-b;dot=-dot
      dot=np.clip(dot,-1,1)
      if dot>.999999:v0=unit((1-f)*a+f*b)
      else:
       th=math.acos(dot);v0=(math.sin((1-f)*th)*a+math.sin(f*th)*b)/math.sin(th)
     else:v0=(1-f)*a+f*b
     vals[key]=v0
   for (i,p),v in vals.items():
    if p=='rotation':local[i,:3,:3]=R.from_quat(v).as_matrix()*self.scale[i]
    elif p=='translation':local[i,:3,3]=v
    else:raise ValueError(p)
  W=np.empty_like(local)
  for i in self.order:W[i]=W[self.pa[i]]@local[i] if i in self.pa else local[i]
  return W
 def mesh(self,i):
  if i in self.meshes:return self.meshes[i]
  n=self.j['nodes'][i];m=self.j['meshes'][n['mesh']]['primitives'];assert len(m)==1
  p=m[0];assert p.get('mode',4)==4 and not p.get('targets')
  a={k:acc(self.j,self.b,x) for k,x in p['attributes'].items()};F=acc(self.j,self.b,p['indices']).reshape(-1,3).astype(int)
  skin=self.j['skins'][n['skin']];J=np.asarray(skin['joints'])[a['JOINTS_0']];IB=acc(self.j,self.b,skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1).astype(float)[a['JOINTS_0']]
  X=a['POSITION'].astype(float);X=np.c_[X,np.ones(len(X))];weights=a['WEIGHTS_0'].astype(float);assert np.max(abs(weights.sum(1)-1))<2e-7
  # Exact weighted world pose, using actual per-node IBM, not inferred default pose.
  B=np.einsum('vkij,vj->vki',IB,X)*weights[...,None]
  out=dict(I=F,J=J,B=B,weight=weights,bind=X[:,:3],name=n['name'])
  self.meshes[i]=out;return out
 def deform(self,W,i):
  m=self.mesh(i);return np.einsum('vkij,vkj->vi',W[m['J']][...,:3,:],m['B'])
 def foot(self,side):
  cfg=P['target']['footMeshes'][side];i=cfg['outsole'];m=self.mesh(i);X=m['bind'];F=m['I'];tx=X[F];c=tx.mean(1);normal=unit(np.cross(tx[:,1]-tx[:,0],tx[:,2]-tx[:,0]));lo=float(X[:,1].min());ball=bind(self.j,self.b)[f'ball_{side}'][:3,3];center=np.array([ball[0],lo,ball[2]])
  eligible=np.flatnonzero((tx[:,:,1].max(1)<=lo+.0015)&(abs(c[:,0]-ball[0])<=.045)&(abs(c[:,2]-ball[2])<=.04)&(normal[:,1]<-.1));a=int(eligible[np.argmin(norm(c[eligible]-center))]);f=P['fixedMaterialContact'][side]
  assert a==f['anchorFace'] and F[a].tolist()==f['anchorIndices'] and len(eligible)==f['eligibleTotal']
  assert np.all(m['J'][m['weight']>0]==self.nm[f'foot_{side}'])
  assert abs(lo-P['target']['restOutsoleMinYMetres'])<1e-8
  return i,a,eligible[eligible!=a]
class Append:
 def __init__(self,j,b):
  self.j=copy.deepcopy(j);self.b=bytearray(b)
 def accessor(self,values):
  x=np.ascontiguousarray(values,dtype='<f4');assert x.ndim==2 and np.isfinite(x).all()
  self.b.extend(b'\0'*((-len(self.b))%4));offset=len(self.b);self.b.extend(x.tobytes());i=len(self.j['bufferViews']);self.j['bufferViews'].append(dict(buffer=0,byteOffset=offset,byteLength=x.nbytes));k=len(self.j['accessors'])
  a=dict(bufferView=i,componentType=5126,count=len(x),type={1:'SCALAR',3:'VEC3',4:'VEC4'}[x.shape[1]])
  if x.shape[1]==1:a.update(min=[float(x.min())],max=[float(x.max())])
  self.j['accessors'].append(a);return k
 def action(self,name,tt,channels,shared=None):
  t=self.accessor(tt[:,None]) if shared is None else shared[0];ms=[];cs=[];ids={}
  for (i,p),data in channels.items():
   o=shared[1][(i,p)] if shared is not None and (i,p) in shared[1] else self.accessor(data)
   ids[i,p]=o;cs.append(dict(sampler=len(ms),target=dict(node=i,path=p)));ms.append(dict(input=t,output=o,interpolation='LINEAR'))
  self.j['animations'].append(dict(name=name,channels=cs,samplers=ms));return t,ids
 def save(self,d):
  self.j['buffers'][0]['byteLength']=len(self.b);body=json.dumps(self.j,separators=(',',':'),ensure_ascii=False).encode();body+=b' '*((-len(body))%4);self.b.extend(b'\0'*((-len(self.b))%4));raw=struct.pack('<4sII',b'glTF',2,28+len(body)+len(self.b))+struct.pack('<II',len(body),0x4e4f534a)+body+struct.pack('<II',len(self.b),0x004e4942)+self.b
  Path(d).write_bytes(raw)
def original_exact(a,b,c,d):
 keys=set(a)|set(c);excluded={'buffers','bufferViews','accessors','animations'}
 return keys==set(a)==set(c) and all(a[k]==c[k] for k in keys-excluded) and d[:len(b)]==b and a['bufferViews']==c['bufferViews'][:len(a['bufferViews'])] and a['accessors']==c['accessors'][:len(a['accessors'])] and a['animations']==c['animations'][:len(a['animations'])] and len(c['animations'])==len(a['animations'])+2 and int(c['buffers'][0]['byteLength'])>=int(a['buffers'][0]['byteLength'])
