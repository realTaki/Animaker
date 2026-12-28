"""Actual role GLB decode, physical edge adjacency, and fixed camera."""
import json,struct,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def parse(p):
 r=Path(p).read_bytes();assert struct.unpack_from('<4sII',r,0)==(b'glTF',2,len(r))
 n,k=struct.unpack_from('<II',r,12);assert k==0x4e4f534a
 j=json.loads(r[20:20+n]);m,k=struct.unpack_from('<II',r,20+n);assert k==0x004e4942 and m==len(r[28+n:])
 return j,r[28+n:]
def accessor(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
 d=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']]);k={'SCALAR':1,'VEC3':3,'VEC2':2}[a['type']]
 return np.ndarray((a['count'],k),d,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',d.itemsize*k),d.itemsize))
def decode(p):
 j,b=parse(p);assert len(j['meshes'])==len(j['nodes'])==1 and j['nodes'][0]['mesh']==0
 pr=j['meshes'][0]['primitives'][0];ids=pr['attributes']
 return j,b,accessor(j,b,ids['POSITION']).copy(),accessor(j,b,pr['indices']).reshape(-1,3).astype(int),accessor(j,b,ids['NORMAL']).copy(),accessor(j,b,ids['TEXCOORD_0']).copy()
def weld(P,F):
 w,iv=np.unique(P,axis=0,return_inverse=True);return w.astype(float),iv.reshape(-1),iv.reshape(-1)[F]
def edges(f):
 E=defaultdict(list)
 for i,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
 assert all(len(v)==2 for v in E.values())
 return np.array(list(E),int),np.array(list(E.values()),int)
def normals(w,f):
 g=w[f];C=np.cross(g[:,1]-g[:,0],g[:,2]-g[:,0]);A=np.linalg.norm(C,axis=1);assert A.min()>0
 return C,A,C/A[:,None]
def fixed_camera(pre,yaw,half=True):
 c=pre['global_alignment'];a=np.radians(yaw)
 x=c['axis']+c['rigid_x_offset_px']*np.cos(a)-c['surface_center_z_px']*np.sin(a)
 if half:return {'yaw':float(yaw),'centerX':float(x/2),'centerY':(pre['crown_common_raw_crop_y']/2-180)/264}
 return float(x),float(pre['crown_common_raw_crop_y'])
def project_raw(w,pre,yaw):
 a=np.radians(yaw);co,si=np.cos(a),np.sin(a);x,y=fixed_camera(pre,yaw,False);H=pre['height_px']
 return np.c_[x+H*(w[:,0]*co-w[:,2]*si),y-H*w[:,1]],w@np.array([si,0,co])
def glb_write(path,j,b):
 r=json.dumps(j,separators=(',',':')).encode();r+=b' '*((-len(r))%4)
 path=Path(path);path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(r)+8+len(b))+struct.pack('<II',len(r),0x4e4f534a)+r+struct.pack('<II',len(b),0x004e4942)+b)
