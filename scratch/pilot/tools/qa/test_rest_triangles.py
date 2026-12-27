import json,struct,unittest,tempfile
from pathlib import Path
import numpy as np
from scratch.pilot.adapters.fit.rest_triangles import mesh_triangles
class TestRestTriangles(unittest.TestCase):
 def test_renamed_two_primitives_normal_uv_mm_scale(self):
  geom=np.array([[0,0,0],[4,0,0],[0,2,0]],'<f4');uv=np.array([[0,0],[1,0],[0,1]],'<f4')
  data=geom.tobytes()+uv.tobytes()+(geom+[0,0,8]).astype('<f4').tobytes()
  gl={'asset':{'version':'2.0'},'buffers':[{'byteLength':len(data)}],'bufferViews':[
   {'buffer':0,'byteOffset':0,'byteLength':36},{'buffer':0,'byteOffset':36,'byteLength':24},{'buffer':0,'byteOffset':60,'byteLength':36}],
   'accessors':[{'bufferView':k,'componentType':5126,'count':3,'type':t} for k,t in enumerate(['VEC3','VEC2','VEC3'])],
   'nodes':[{'name':'New avatar cranium','mesh':0}],'meshes':[{'primitives':[{'attributes':{'POSITION':k,'TEXCOORD_0':1}} for k in [0,2]]}]}
  j=json.dumps(gl).encode();j+=b' '*(-len(j)%4)
  buf=b'glTF'+struct.pack('<II',2,28+len(j)+len(data))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(data),b'BIN\0')+data
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'secondary.glb';p.write_bytes(buf);m=np.diag([.002,.002,.002,1.]);m[:3,3]=[.3,.5,.7]
   t=mesh_triangles(p,node='New avatar cranium',primitive_ids=[0,1],keep_face=None,node_to_fit=m);self.assertEqual(t.shape,(2,3,3));np.testing.assert_allclose(t[1,1],[.308,.5,.716])
   tt=mesh_triangles(p,node=0,primitive_ids=None,keep_face=lambda k,a,t:np.full(len(t),k==1),node_to_fit=m);np.testing.assert_equal(tt,t[1:])
