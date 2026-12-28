from pathlib import Path
import sys,json,struct,collections,os
import numpy as np
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO'])/'base/qa'))
from strict_crossing_gate import cross_exact
def read(p):
 r=Path(p).read_bytes();l=struct.unpack_from('<I',r,12)[0];g=json.loads(r[20:20+l]);b=r[28+l:]
 def get(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt={5125:'<u4',5126:'<f4'}[a['componentType']];z={'SCALAR':1,'VEC3':3}[a['type']];return np.frombuffer(b,dtype=dt,count=a['count']*z,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,z)
 D={}
 for m in g['meshes']:
  x=m['primitives'][0];D[m['name']]=(get(x['attributes']['POSITION']).astype(float),get(x['indices']).reshape(-1,3))
 return D
z={}
for arm,src in [('baseline',str(Path(os.environ['PILOT_BASELINE'])/'candidate.glb')),('compressed','compressed.glb')]:
 d=read(src);k='Continuous torso · waist shoulder neck';n='Fitted dark high-neck crop top';a,b=d[k];c,e=d[n];q=cross_exact(a,b,c,e)
 z[arm]={'torso_top_crossPairs':len(q),'first':q[:10].tolist()}
 print(arm,z[arm])
Path('diagnostic-torso-top.json').write_text(json.dumps(z,indent=2))
