"""Run: python -B -m unittest discover -s base/qa -p 'test_strict_crossing_gate.py'."""
import unittest
import numpy as np
import json,struct,tempfile
from pathlib import Path
import strict_crossing_gate as g

class StrictCrossing(unittest.TestCase):
    def setUp(self):
        self.v=np.array([[-1,-1,0],[1,-1,0],[0,1,0],[-.2,-.2,-1],[.1,0,1],[.5,-.1,-1],
                         [0,2,0],[.78,.78,-1],[.88,.78,1],[.78,.88,1]],float)
        self.f=np.array([[0,1,2],[3,4,5],[1,2,6],[7,8,9]],int)
    def test_two_true_crossings_three_scales(self):
        v=np.concatenate((self.v,self.v+[3,0,0]));f=np.concatenate((self.f,self.f+len(self.v)))
        for u in (.001,1,1000):
            self.assertEqual(g.exact(v*u,f,np.ones(len(f),bool)).tolist(),[[0,1],[4,5]])
    def test_overlapping_aabb_but_disjoint_surfaces(self):
        f=self.f[[0,3]]
        self.assertEqual(g.candidates(self.v,f,np.ones(2,bool)).tolist(),[[0,1]])
        self.assertEqual(g.exact(self.v,f,np.ones(2,bool)).size,0)
    def test_shared_edges_are_not_intersections(self):
        self.assertEqual(g.candidates(self.v,self.f[[0,2]],np.ones(2,bool)).size,0)
    def test_contact_vs_full_crossing(self):
        # Both nonadjacent. First has one vertex touching an interior point; second is strictly coplanar.
        A=self.v[self.f[0]];T=np.array([[0,0,0],[.1,0,1],[.4,.3,1]],float);C=A*.45
        for other in (T,C):
            p=np.concatenate((A,other));f=np.arange(6).reshape(2,3)
            self.assertEqual(g.exact(p,f,np.ones(2,bool)).size,0)
    def test_region_is_against_all_triangles(self):
        self.assertEqual(g.exact(self.v,self.f,np.array([False,True,False,False])).tolist(),[[0,1]])
        self.assertEqual(g.exact(self.v,self.f,np.array([False,False,True,True])).size,0)
    def test_reasoned_hash_pinned_exception(self):
        s={'assetSha256':'exact','node':'mesh','primitive':0,'pairs':[{'triangles':[1,0],'reason':'intended integral joint'}]}
        old=np.array([[0,1],[4,5]]);self.assertEqual(g.acknowledged(s,'exact','mesh',0,old),{(0,1):'intended integral joint'})
        for key,val in [('assetSha256','old'),('node','other'),('primitive',1),('pairs',[{'triangles':[0,1],'reason':'  '}]),('pairs',[{'triangles':[0,7],'reason':'stale'}])]:
            with self.assertRaises(ValueError):g.acknowledged(dict(s,**{key:val}),'exact','mesh',0,old)
    def test_real_gltf_morph_can_cross_in_a_clean_rest_mesh(self):
        # One triangle is initially above the other, then bends fully through it at shape=1.
        F=np.array([[0,1,2],[3,4,5]],'<u2');P=self.v[:6].astype('<f4').copy();D=np.zeros_like(P)
        P[3:,2]=1;D[3:,2]=np.array([-2.,0.,-2.])
        attrs=[P.tobytes(),D.tobytes(),F.tobytes()];off=0;views=[];binary=b''
        for blob in attrs:views.append({'buffer':0,'byteOffset':off,'byteLength':len(blob)});binary+=blob;off+=len(blob)
        d={'asset':{'version':'2.0'},'buffers':[{'byteLength':len(binary)}],'bufferViews':views,
           'accessors':[{'bufferView':0,'componentType':5126,'count':6,'type':'VEC3'},
                        {'bufferView':1,'componentType':5126,'count':6,'type':'VEC3'},
                        {'bufferView':2,'componentType':5123,'count':6,'type':'SCALAR'}],
           'nodes':[{'name':'Skin','mesh':0}],'meshes':[{'extras':{'targetNames':['Bend']},
           'primitives':[{'attributes':{'POSITION':0},'indices':2,'targets':[{'POSITION':1}]}]}]}
        js=json.dumps(d,separators=(',',':')).encode();js+=b' '*(-len(js)%4);binary+=bytes(-len(binary)%4)
        chunks=struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(binary),bytes([66,73,78,0]))+binary
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'object.glb';f.write_bytes(struct.pack('<4sII',b'glTF',2,12+len(chunks))+chunks)
            _,p,ix,_=g.mesh(f,'Skin',0);_,m,_,_=g.mesh(f,'Skin',0,{'Bend':1})
            self.assertEqual(g.exact(p,ix,np.ones(2,bool)).size,0);self.assertEqual(g.exact(m,ix,np.ones(2,bool)).tolist(),[[0,1]])
            with self.assertRaises(ValueError):g.mesh(f,'Skin',0,{'unknown':1})
            spec={'assetSha256':'s','primitive':0,'node':'Skin','pairs':[]}
            with self.assertRaises(ValueError):g.acknowledged(spec,'s','Skin',0,[],{'Bend':1})
if __name__=='__main__':unittest.main()

