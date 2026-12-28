"""Pinned input GLB decode and source-safe actual stock image scoring utilities."""
from pathlib import Path
import sys,json,hashlib,struct,base64,io,numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;P=json.loads((D/'protocol.json').read_text());W,H=280,350
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def glb(p):
 r=Path(p).read_bytes();h=hashlib.sha256(r).hexdigest();assert h==P['fixture']['sourceGLBSHA256'];n,k=struct.unpack_from('<II',r,12);assert k==0x4e4f534a and struct.unpack_from('<4sII',r,0)==(b'glTF',2,len(r));j=json.loads(r[20:20+n]);n2,k2=struct.unpack_from('<II',r,20+n);assert k2==0x004e4942 and len(r[28+n:])==n2;return j,r[28+n:],h
def arr(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']];assert not a.get('sparse');return np.ndarray((a['count'],n),dt,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*n),dt.itemsize)).copy()
def decode(s):
 a=np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert('RGB'));assert a.shape==(H,W,3);return a
def pix(x,c):return np.all(x==np.asarray(c),axis=-1)
def owner(x):
 o=np.zeros(x.shape[:2],np.uint8)
 for i,c in [(1,[255,0,0]),(2,[0,255,0]),(3,[0,0,255]),(4,[255,255,0]),(5,[255,0,255]),(6,[0,255,255])]:o[pix(x,c)]=i
 return o
def shade(x):
 assert np.all(pix(x,[0,0,0])|pix(x,[0,255,0])|pix(x,[255,0,255]));return pix(x,[255,0,255]),~pix(x,[0,0,0])
def regions(x):
 # red/yellow positive side, green/cyan negative; yellow/cyan nose
 right=pix(x,[255,0,0])|pix(x,[255,255,0]);left=pix(x,[0,255,0])|pix(x,[0,255,255]);return right,left,pix(x,[255,255,0]),pix(x,[0,255,255])
