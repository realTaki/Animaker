"""Read actual standard glTF data. Native world skinning and staged weight-only export."""
import struct,json,hashlib,io
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clamp(v):return float(np.clip(v,0,1))
def weights(v):
 v=clamp(v);u=v*3;i=min(int(u),2);f=u-i;a=np.zeros(3)
 if i:a[i-1]=1-f
 a[i]=f
 return a
class GLB:
 def __init__(self,path):
  self.path=Path(path);self.raw=self.path.read_bytes();b=self.raw;magic,ver,n=struct.unpack_from('<4sII',b);assert magic==b'glTF'and ver==2 and n==len(b)
  n,k=struct.unpack_from('<II',b,12);assert k==0x4e4f534a;self.d=json.loads(b[20:20+n]);off=20+n;nn,k=struct.unpack_from('<II',b,off);assert k==0x004e4942;self.bin=memoryview(b)[off+8:off+8+nn]
  self.nodes=self.d['nodes'];self.pa={c:i for i,n in enumerate(self.nodes)for c in n.get('children',[])}
  self.parts={};self.im=[]
  for i,n in enumerate(self.nodes):
   if 'mesh'not in n:continue
   m=self.d['meshes'][n['mesh']];assert len(m['primitives'])==1;p=m['primitives'][0];a=p['attributes'];parts={k:self.acc(v)for k,v in a.items()};parts['I']=self.acc(p['indices']).reshape(-1,3).astype(int);parts.update({'name':n.get('name',str(i)),'material':p['material'],'targets':[dict((k,self.acc(v))for k,v in t.items())for t in p.get('targets',[])],'target_names':m.get('extras',{}).get('targetNames',[]),'node':i,'skin':n.get('skin'),'side':n.get('extras',{}).get('side')})
   self.parts[i]=parts
  for im in self.d.get('images',[]):
   v=self.d['bufferViews'][im['bufferView']];off=v.get('byteOffset',0);self.im.append(np.asarray(Image.open(io.BytesIO(self.bin[off:off+v['byteLength']])).convert('RGB')))
  self.skins=[]
  for s in self.d['skins']:
   self.skins.append((np.asarray(s['joints'],int),self.acc(s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1).astype(float)))
 def acc(self,i):
  a=self.d['accessors'][i];v=self.d['bufferViews'][a['bufferView']];ct=np.dtype({5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];assert not a.get('sparse')and v.get('buffer',0)==0
  r=np.ndarray((a['count'],n),ct,buffer=self.bin,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*ct.itemsize),ct.itemsize)).copy()
  if a.get('normalized',False):r=r.astype(float)/np.iinfo(ct).max
  return r
 def matrix(self,i,yaw):
  n=self.nodes[i]
  if 'matrix'in n:return np.array(n['matrix']).reshape(4,4).T
  m=np.eye(4);r=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()
  if i==8:r=r@Rotation.from_euler('y',yaw,degrees=True).as_matrix()
  m[:3,:3]=r@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0]);return m
 def globals(self,yaw=0):
  out={}
  def one(i):
   if i not in out:out[i]=(one(self.pa[i]) if i in self.pa else np.eye(4))@self.matrix(i,yaw)
   return out[i]
  return np.asarray([one(i)for i in range(len(self.nodes))])
 def headframe(self):
  M=self.globals()[8];O=M[:3,3];R=M[:3,:3]/np.linalg.norm(M[:3,:3],axis=0);assert np.linalg.det(R)>.999;return O,R
 def pose(self,L=0,R=0,yaw=0,subset=None):
  W=self.globals(yaw);Hw,HR=self.headframe();outs={}
  sk=[W[j]@I for j,I in self.skins]
  for i,p in self.parts.items():
   if subset is not None and i not in subset:continue
   P=p['POSITION'].astype(float);N=p['NORMAL'].astype(float);v=L if p['side']=='L'else R if p['side']=='R'else 0
   if p['target_names']==['Blink_1_3','Blink_2_3','Blink']:
    wt=weights(v)
    for q,z in zip(p['targets'],wt):
     P+=q['POSITION']*z
     if 'NORMAL'in q:N+=q['NORMAL']*z
   w=p['skin'];P4=np.c_[P,np.ones(len(P))]
   if w is None:
    M=W[i];X=(P4@M.T)[:,:3];NN=N@np.linalg.inv(M[:3,:3])
   else:
    J=p['JOINTS_0'].astype(int);Q=p['WEIGHTS_0'].astype(float);G=sk[w][J]
    X=np.einsum('nv,nvij,nj->ni',Q,G,P4)[:,:3];NN=np.einsum('nv,nvij,nj->ni',Q,G[:,:,:3,:3],N)
   X=(X-Hw)@HR;NN=NN@HR;NN/=np.maximum(1e-12,np.linalg.norm(NN,axis=1))[:,None]
   outs[i]={'P':X,'N':NN,'F':p['I']}
  return outs
 def material(self,i):
  p=self.parts[i];m=self.d['materials'][p['material']];a=m.get('pbrMetallicRoughness',{});B=np.asarray(a.get('baseColorFactor',[1,1,1,1])[:3]);V=p.get('COLOR_0',np.ones((len(p['POSITION']),3)))[:,:3]*B
  t=a.get('baseColorTexture');uv=np.zeros((len(V),2));tid=-1
  if t is not None:uv=p['TEXCOORD_'+str(t.get('texCoord',0))];tid=self.d['textures'][t['index']]['source']
  return V.astype(np.float32),uv.astype(np.float32),tid,int('KHR_materials_unlit'in m.get('extensions',{}))
def export_control_clips(src,rosters,out):
 """Append only independent three-weight samples and actual Head pose, keep binary prefix."""
 import copy
 d=copy.deepcopy(src.d);B=bytearray(src.bin);orig=len(B)
 def add_arr(a,typ):
  a=np.ascontiguousarray(a,dtype='<f4')
  while len(B)%4:B.append(0)
  off=len(B);B.extend(a.tobytes());vi=len(d['bufferViews']);d['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':a.nbytes})
  c=a.shape[0];ac={'bufferView':vi,'byteOffset':0,'componentType':5126,'count':c,'type':typ}
  if typ=='SCALAR':ac['min']=[float(a.min())];ac['max']=[float(a.max())]
  ai=len(d['accessors']);d['accessors'].append(ac);return ai
 subjects={i:p['side']for i,p in src.parts.items()if p['target_names']==['Blink_1_3','Blink_2_3','Blink']};assert len(subjects)==14
 order=[]
 for name,rows in rosters.items():
  t=np.arange(len(rows),dtype=np.float32)/12.;ta=add_arr(t,'SCALAR');channels=[];samplers=[]
  for i,side in subjects.items():
   vals=np.array([weights(r[side])for r in rows],np.float32).reshape(-1);ai=add_arr(vals,'SCALAR');si=len(samplers);samplers.append({'input':ta,'output':ai,'interpolation':'LINEAR'});channels.append({'sampler':si,'target':{'node':i,'path':'weights'}})
  rs=Rotation.from_quat(src.nodes[8]['rotation'])*Rotation.from_euler('y',np.asarray([r['yaw']for r in rows])[:,None],degrees=True);ai=add_arr(rs.as_quat().astype(np.float32),'VEC4');si=len(samplers);samplers.append({'input':ta,'output':ai,'interpolation':'LINEAR'});channels.append({'sampler':si,'target':{'node':8,'path':'rotation'}})
  d['animations'].append({'name':name,'samplers':samplers,'channels':channels});order.append({'name':name,'frames':len(rows)})
 d['buffers'][0]['byteLength']=len(B);j=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*((-len(j))%4);B.extend(b'\0'*((-len(B))%4))
 data=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(B))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(B),0x004e4942)+B
 Path(out).write_bytes(data);assert B[:orig]==src.bin
 return {'original_glb_sha256':SHA(src.path),'derived_glb_sha256':SHA(out),'original_binary_prefix_bytes':orig,'original_binary_prefix_exact':True,'original_animations':len(src.d['animations']),'added_clips':order,'weights_nodes':list(subjects)}
