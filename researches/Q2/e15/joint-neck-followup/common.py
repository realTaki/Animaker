"""Exact old standard GLB reader preserving raw binary and accessor layout."""
from pathlib import Path
import hashlib,json,struct,numpy as np
D=Path(__file__).resolve().parent
CFG=json.loads((D/'config.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_glb(path):
 b=Path(path).read_bytes();magic,ver,total=struct.unpack_from('<4sII',b,0);assert magic==b'glTF'and ver==2 and total==len(b);n,typ=struct.unpack_from('<I4s',b,12);assert typ==b'JSON';doc=json.loads(b[20:20+n]);bs,typ=struct.unpack_from('<I4s',b,20+n);assert typ==b'BIN\0' and 28+n+bs==len(b);bo=28+n;pr=doc['meshes'][0]['primitives'][0];assert len(doc['meshes'])==len(doc['nodes'])==1
 def acc(i):
  a=doc['accessors'][i];v=doc['bufferViews'][a['bufferView']];off=bo+v.get('byteOffset',0)+a.get('byteOffset',0);kind={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']];dim={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']];x=np.frombuffer(b,dtype=kind,count=a['count']*dim,offset=off).reshape(-1,dim);assert 'byteStride' not in v;return x,off
 P,po=acc(pr['attributes']['POSITION']);N,no=acc(pr['attributes']['NORMAL']);UV,uo=acc(pr['attributes']['TEXCOORD_0']);F,fo=acc(pr['indices']);F=F.reshape(-1,3);assert P.shape==N.shape==(73*73,3)and UV.shape==(73*73,2)and F.shape==(10224,3);assert np.isfinite(P).all()and np.isfinite(N).all()
 return {'bytes':b,'doc':doc,'binary_offset':bo,'P':P,'N':N,'UV':UV,'F':F,'po':po,'no':no,'json_raw':b[:bo]}
def arr_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def camera(yaw):
 c=CFG['fixed_cameras'];t=np.radians(yaw);x=(c['axis']+c['rigid_x_offset_px']*np.cos(t)-c['surface_center_z_px']*np.sin(t))/2
 return {'yaw':float(yaw),'centerX':float(x),'centerY':(CFG['top']/2-180)/264}
