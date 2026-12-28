"""Fixed camera/source extraction, actual GLB decode and physical pose utilities."""
import json,hashlib,struct,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from PIL import Image
D=Path(__file__).resolve().parent;P=json.loads((D/'protocol.json').read_text());W,H=280,350;S=.414/350
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def glb(path,expected=None):
 r=Path(path).read_bytes();h=hashlib.sha256(r).hexdigest()
 if expected:assert h==expected
 n,k=struct.unpack_from('<II',r,12);assert k==0x4e4f534a and struct.unpack_from('<4sII',r)==(b'glTF',2,len(r))
 j=json.loads(r[20:20+n]);n2,k2=struct.unpack_from('<II',r,20+n);assert k2==0x004e4942 and len(r[28+n:])==n2
 return j,r[28+n:],h
def arr(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];assert not a.get('sparse')
 return np.ndarray((a['count'],n),dt,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*n),dt.itemsize)).copy()
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def world(j):
 par={c:i for i,a in enumerate(j['nodes'])for c in a.get('children',[])};cache={}
 def rec(i):
  if i in cache:return cache[i]
  a=j['nodes'][i];L=np.eye(4)
  if 'matrix'in a:L=np.array(a['matrix']).reshape(4,4).T
  else:L[:3,:3]=R.from_quat(a.get('rotation',[0,0,0,1])).as_matrix()*np.array(a.get('scale',[1,1,1]));L[:3,3]=a.get('translation',[0,0,0])
  cache[i]=rec(par[i])@L if i in par else L
  return cache[i]
 return np.array([rec(i)for i in range(len(j['nodes']))])
def geom(j,b,M,node):
 n=j['nodes'][node];m=j['meshes'][n['mesh']];p=m['primitives'][0];assert len(m['primitives'])==1
 a={k:arr(j,b,i)for k,i in p['attributes'].items()};skin=j['skins'][n['skin']];ib=arr(j,b,skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1).astype(float)
 jb=np.asarray(skin['joints'])[a['JOINTS_0']];K=np.sum((M[skin['joints']]@ib)[a['JOINTS_0']]*a['WEIGHTS_0'][...,None,None],axis=1)
 h=j['nodes'][int(jb[np.unravel_index(np.argmax(a['WEIGHTS_0']),a['WEIGHTS_0'].shape)])]['name'];pos=a['POSITION'].astype(float);pw=np.einsum('vij,vj->vi',K[:,:3,:3],pos)+K[:,:3,3];f=arr(j,b,p['indices']).reshape(-1,3).astype(int);return dict(P=pos,N=a['NORMAL'].astype(float),Pworld=pw,K=K,F=f,p=p,m=m,attrs=a,joints=jb,skin=skin)
def camera(frame):
 a=P['trueSourceCamera']['fixedTrainingAnchors'];xs=[x['frame']for x in a]
 r={'frame':int(frame),'yaw':float(np.interp(frame,xs,[x['yaw']for x in a])),'shiftX':float(np.interp(frame,xs,[x['shiftX']for x in a])),'roi':[int(np.floor(np.interp(frame,xs,[x['roi'][i]for x in a])+.5))for i in range(4)]}
 return r
def at_yaw(yaw):
 a=P['trueSourceCamera']['fixedTrainingAnchors'];return {'yaw':float(yaw),'shiftX':float(np.interp(yaw,[x['yaw']for x in a],[x['shiftX']for x in a]))}
def project(X,cam):
 yaw=np.deg2rad(cam['yaw']);r=np.array([np.cos(yaw),0.,-np.sin(yaw)]);return np.c_[140+X@r/S+cam['shiftX'],175-(X[:,1]-1.615)/S]
def label(rgb,admit):
 c=np.asarray(rgb,dtype=float);r,g,b=c.transpose(2,0,1);l=.299*r+.587*g+.114*b;z=np.zeros(admit.shape,np.uint8)
 blue=(b-r>=8)&(b-g>=-3)&admit;dark=(l<130)&~blue&admit;white=(np.minimum(np.minimum(r,g),b)>=208)&(r-b<=18)&~blue&~dark&admit
 z[dark]=1;z[white]=2;z[blue]=3
 return z
def source_label(path,frame):
 from scipy.ndimage import binary_dilation,label as connected
 x=np.asarray(Image.open(path).convert('RGB'));r=camera(frame)['roi'];m=np.zeros((H,W),bool);m[r[1]:r[3],r[0]:r[2]]=True;z=label(x,m);original=z>0;l,n=connected(binary_dilation(original,structure=np.ones((3,3),bool)),structure=np.ones((3,3),bool));count=np.bincount(l[original],minlength=n+1);count[0]=0;chosen=int(np.argmax(count));return np.where(l==chosen,z,0).astype(np.uint8)
def ids(rgb):
 x=np.asarray(rgb,dtype=np.uint8);z=np.zeros(x.shape[:2],np.uint8)
 z[(x[:,:,0]>200)&(x[:,:,1]<20)&(x[:,:,2]<20)]=1;z[(x[:,:,1]>200)&(x[:,:,0]<20)&(x[:,:,2]<20)]=2;z[(x[:,:,2]>200)&(x[:,:,0]<20)&(x[:,:,1]<20)]=3;z[(x[:,:,0]>200)&(x[:,:,1]>200)&(x[:,:,2]<20)]=4
 return z
def extract(video,target,frames):
 import cv2
 assert sha(video)==P['sourceVideoSha256'];target.mkdir(exist_ok=False);cap=cv2.VideoCapture(str(video))
 try:
  assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))==(1280,720,720)
  for f in range(max(frames)+1):
   ok,bgr=cap.read();assert ok
   if f not in frames:continue
   im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).transform((840,1050),Image.Transform.AFFINE,(460/750,0,640-140*460/250,0,460/750,52-40*460/250),resample=Image.Resampling.BILINEAR,fillcolor=(0,0,0)).resize((W,H),Image.Resampling.LANCZOS);im.save(target/f'source-{f:03d}.png')
 finally:cap.release()
 return {str(f):sha(target/f'source-{f:03d}.png')for f in frames}
