"""Original low-dimensional open dental arch and calibrated generic geometry utilities."""
from pathlib import Path
import json,hashlib,ctypes,struct
import numpy as np
HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'config.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def make(params):
 tx,ty,tz,a,b,degrees,w0,ws,h0,hs,ys,tilt,p,canine,ridge,taper=map(float,params)
 t=np.linspace(-1,1,C['stations']);u=np.linspace(0,1,C['cross_section_samples']);span=np.deg2rad(degrees);th=t*span
 cen=np.stack([tx+a*np.sin(th),ty+ys*t*t,tz+b*(np.cos(th)-(1+np.cos(span))/2)],axis=1)
 out=unit(np.stack([b*np.sin(th),np.zeros_like(th),a*np.cos(th)],axis=1))
 w=w0*(1+(ws-1)*t*t)*(1-(1-taper)*abs(t)**8)
 h=h0*(1+(hs-1)*t*t)+canine*np.exp(-((abs(t)-.48)/.12)**2)+ridge*(.5+.5*np.cos(8*np.pi*t))*np.exp(-(abs(t)/.8)**6)
 cross=np.cos(np.pi*u);down=np.maximum(0,np.sin(np.pi*u))**p;down[[0,-1]]=0
 P=cen[:,None,:]+out[:,None,:]*(.5*w[:,None,None]*cross[None,:,None]);P[:,:,1]+=tilt*cross[None,:]-h[:,None]*down[None,:]
 F=[];k=len(u)
 for i in range(len(t)-1):
  for j in range(k-1):
   A=i*k+j;B=A+k;C_=B+1;D=A+1
   F.extend([[A,C_,B],[A,D,C_]])
 return P.reshape(-1,3),np.array(F,np.int32)
def camera(view,S):
 a,b=np.deg2rad(view);r=np.array([np.cos(a),0.,-np.sin(a)]);v=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);u=np.cross(v,r)
 return np.stack([r,u,v]),S/C['ortho_width_mm']
def face_normal(P,F):
 t=P[F];return unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))
def vertex_normal(P,F):
 t=P[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);V=np.zeros_like(P)
 for k in range(3):np.add.at(V,F[:,k],n)
 return unit(V)
class Raster:
 def __init__(self,lib):
  fn=ctypes.CDLL(str(Path(lib).resolve())).raster;fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*6;fn.restype=None;self.fn=fn
 def __call__(self,P,F,view,S):
  R,k=camera(view,S);Q=P@R.T;Q[:,:2]*=k;Q[:,1]*=-1;Q[:,:2]+=S/2
  Q=np.ascontiguousarray(Q,dtype=np.float64);F=np.ascontiguousarray(F,dtype=np.int32);N=np.ascontiguousarray(face_normal(P,F)@R.T,dtype=np.float64)
  depth=np.full((S,S),-np.inf);id=np.full((S,S),-1,np.int32);normal=np.zeros((S,S,3))
  self.fn(len(F),S,*[ctypes.c_void_p(x.ctypes.data) for x in (Q,F,N,depth,id,normal)])
  return id>=0,depth,normal,id
def write_glb(out,P,F):
 p=((P+np.array(C['camera_origin_source_mm']))*.001).astype('<f4');n=vertex_normal(P,F).astype('<f4');idx=F.astype('<u2').ravel();buf=b'';av=[];bv=[]
 for a,ty,targ,ctype in [(p,'VEC3',34962,5126),(n,'VEC3',34962,5126),(idx,'SCALAR',34963,5123)]:
  while len(buf)%4:buf+=b'\0'
  i=len(buf);raw=a.tobytes();buf+=raw;bv.append(dict(buffer=0,byteOffset=i,byteLength=len(raw),target=targ))
  info=dict(bufferView=len(bv)-1,componentType=ctype,count=len(a),type=ty)
  if a is p:info.update(min=p.min(0).tolist(),max=p.max(0).tolist())
  av.append(info)
 buf+=b'\0'*((-len(buf))%4)
 g={'asset':{'version':'2.0','generator':'Original Animake dental arch study'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'name':'Original upper dental arch','mesh':0}],'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'material':0,'mode':4}]}],'materials':[{'name':'Neutral tooth clay','pbrMetallicRoughness':{'baseColorFactor':[.87,.85,.81,1.],'metallicFactor':0,'roughnessFactor':.9},'doubleSided':False}],'buffers':[{'byteLength':len(buf)}],'bufferViews':bv,'accessors':av}
 js=json.dumps(g,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
 Path(out).write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
def read_glb(out):
 b=Path(out).read_bytes();m,v,l=struct.unpack_from('<4sII',b);assert (m,v,l)==(b'glTF',2,len(b));j,typ=struct.unpack_from('<I4s',b,12);assert typ==b'JSON';g=json.loads(b[20:20+j]);bl,typ=struct.unpack_from('<I4s',b,20+j);assert typ==b'BIN\0'
 raw=b[28+j:28+j+bl];assert len(raw)==bl==g['buffers'][0]['byteLength']
 def get(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];d={5126:'<f4',5123:'<u2'}[a['componentType']];k={'VEC3':3,'SCALAR':1}[a['type']];return np.frombuffer(raw,dtype=d,count=a['count']*k,offset=v['byteOffset']).reshape(-1,k).copy()
 pr=g['meshes'][g['nodes'][0]['mesh']]['primitives'][0];assert pr['mode']==4 and 'matrix' not in g['nodes'][0]
 P,N,I=get(pr['attributes']['POSITION']),get(pr['attributes']['NORMAL']),get(pr['indices']).reshape(-1,3)
 return P.astype(float)*1000-np.array(C['camera_origin_source_mm']),I.astype(np.int32),N.astype(float)
