"""Asset-free regression fixtures for topology_gate.py. Run: python -B -m unittest discover -p 'test_*.py'"""
import json,struct,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from topology_gate import main

def fixture(path,variant='rest'):
 data=bytearray();views=[];acc=[]
 def buf(b):
  while len(data)%4:data.append(0)
  k=len(data);data.extend(b);views.append(dict(buffer=0,byteOffset=k,byteLength=len(b)));return len(views)-1
 def attr(b,ct,t,n,**extra):acc.append(dict(bufferView=buf(b),componentType=ct,type=t,count=n,**extra));return len(acc)-1
 v1=[0,0,0,1,0,0,0,1.10 if variant=='shape' else 1,0];p=attr(struct.pack('<9f',*v1),5126,'VEC3',3)
 if variant=='sparse':acc.append(dict(type='VEC2',componentType=5126,count=3,sparse=dict(count=2,indices=dict(bufferView=buf(bytes([1,2])),componentType=5121),values=dict(bufferView=buf(struct.pack('<4f',1,0,0,1))))));uv=len(acc)-1
 else:uv=attr(struct.pack('<6f',0,0,1,0,0,0.5 if variant=='uv' else 1),5126,'VEC2',3)
 if variant=='swap':idx=attr(struct.pack('<3I',0,2,1),5125,'SCALAR',3)
 elif variant=='sparse':idx=attr(struct.pack('<3I',0,1,2),5125,'SCALAR',3)
 else:idx=attr(struct.pack('<3H',0,1,2),5123,'SCALAR',3)
 while len(data)%4:data.append(0)
 j=dict(asset={'version':'2.0'},buffers=[dict(byteLength=len(data))],nodes=[dict(name='Fixture',mesh=0)],scenes=[dict(nodes=[0])],scene=0,bufferViews=views,accessors=acc,meshes=[dict(primitives=[dict(attributes=dict(POSITION=p,TEXCOORD_0=uv),indices=idx)])])
 raw=json.dumps(j,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4);body=struct.pack('<I4s',len(raw),b'JSON')+raw+struct.pack('<I4s',len(data),b'BIN\x00')+data
 path.write_bytes(struct.pack('<4sII',b'glTF',2,len(body)+12)+body)
class TestGate(unittest.TestCase):
 def check(self,v):
  with tempfile.TemporaryDirectory() as temp:
   a=Path(temp)/'a.glb';b=Path(temp)/'b.glb';fixture(a);fixture(b,v)
   return main(SimpleNamespace(old=a,new=b,node='Fixture',primitive=0,keep=['TEXCOORD_0'],fold_gate=True))
 def test_shape_edit_with_same_semantics(self):
  r=self.check('shape');self.assertTrue(r['passed']);self.assertGreater(r['shapeDelta']['maxObjectUnits'],.05)
 def test_different_storage_same_semantics(self):self.assertTrue(self.check('sparse')['passed'])
 def test_triangle_order_not_same(self):self.assertFalse(self.check('swap')['checks']['sameTopology'])
 def test_uv_changed(self):self.assertFalse(self.check('uv')['checks']['TEXCOORD_0'])

