"""Analytic input-contract tests only; actual native replay is separate."""
import copy
import json
import struct
import unittest
import numpy as np
from native_skin_palette import NativeGLB, pack, compact_native_skin_palette


def fixture():
    d={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0,3]}],
       'nodes':[{'children':[1,2]},{},{},{'mesh':0,'skin':0}],
       'meshes':[{'primitives':[{'attributes':{},'indices':None,'mode':4}]}],
       'skins':[{'joints':[1,2],'skeleton':0,'inverseBindMatrices':None}],
       'bufferViews':[],'accessors':[],'buffers':[{'byteLength':0}]}
    buf=bytearray()
    def add(x,typ,cmp):
        while len(buf)%4:buf.append(0)
        x=np.ascontiguousarray(x)
        i=len(d['bufferViews']);d['bufferViews'].append({'buffer':0,'byteOffset':len(buf),'byteLength':x.nbytes});buf.extend(x.tobytes())
        j=len(d['accessors']);d['accessors'].append({'bufferView':i,'componentType':cmp,'count':len(x),'type':typ});return j
    p=d['meshes'][0]['primitives'][0]
    p['attributes']['POSITION']=add(np.array([[0,0,0],[1,0,0],[0,1,0]],'<f4'),'VEC3',5126)
    p['attributes']['JOINTS_0']=add(np.array([[1,0,0,0],[1,0,0,0],[1,0,0,0]],'<u2'),'VEC4',5123)
    p['attributes']['WEIGHTS_0']=add(np.array([[1,0,0,0],[1,0,0,0],[1,0,0,0]],'<f4'),'VEC4',5126)
    p['indices']=add(np.array([0,1,2],'<u2'),'SCALAR',5123)
    d['skins'][0]['inverseBindMatrices']=add(np.repeat(np.eye(4,dtype='<f4').reshape(1,16),2,axis=0),'MAT4',5126)
    return d,buf


class PaletteTests(unittest.TestCase):
    def reject(self, change):
        d,b=fixture();change(d,b)
        with self.assertRaises(ValueError):compact_native_skin_palette(pack(d,bytes(b)))

    def test_exact_preserved_payload(self):
        d,b=fixture();source=pack(d,bytes(b));out,r=compact_native_skin_palette(source);g=NativeGLB(source);h=NativeGLB(out)
        self.assertEqual(r['paletteSizes'],[1]);self.assertEqual(h.doc['skins'][0]['joints'],[2])
        p=g.doc['meshes'][0]['primitives'][0];q=h.doc['meshes'][0]['primitives'][0]
        for k in ('POSITION','WEIGHTS_0'):self.assertEqual(g.array(p['attributes'][k]).tobytes(),h.array(q['attributes'][k]).tobytes())
        self.assertEqual(g.array(p['indices']).tobytes(),h.array(q['indices']).tobytes())
        self.assertTrue(np.all(h.array(q['attributes']['JOINTS_0'])==0));self.assertEqual(source,pack(d,bytes(b)))

    def test_shared_skinned_mesh(self):
        self.reject(lambda d,b:d['nodes'].append({'mesh':0,'skin':0}))

    def test_shared_unskinned_mesh(self):
        self.reject(lambda d,b:d['nodes'].append({'mesh':0}))

    def test_distinct_bind_domain(self):
        self.reject(lambda d,b:d['skins'].append({**d['skins'][0],'joints':[2,1]}))

    def test_unknown_extension(self):
        self.reject(lambda d,b:d.update(extensionsUsed=['KHR_unqualified']))

    def test_unknown_nested_reference(self):
        self.reject(lambda d,b:d['nodes'][3].update(extras={'hiddenAccessor':2}))

    def test_sparse_accessor(self):
        self.reject(lambda d,b:d['accessors'][0].update(sparse={}))

    def test_unknown_mesh_reference(self):
        self.reject(lambda d,b:d['meshes'][0]['primitives'][0].update(customAccessor=0))

    def test_nonexistent_accessor(self):
        self.reject(lambda d,b:d['meshes'][0]['primitives'][0]['attributes'].update(NORMAL=99))

    def test_invalid_joint_index_even_zero_slot(self):
        def edit(d,b):
            a=d['accessors'][1];o=d['bufferViews'][a['bufferView']]['byteOffset'];struct.pack_into('<H',b,o+2,99)
        self.reject(edit)

    def test_negative_weight(self):
        def edit(d,b):
            a=d['accessors'][2];o=d['bufferViews'][a['bufferView']]['byteOffset'];struct.pack_into('<f',b,o,-1)
        self.reject(edit)

    def test_nonfinite_weight(self):
        def edit(d,b):
            a=d['accessors'][2];o=d['bufferViews'][a['bufferView']]['byteOffset'];struct.pack_into('<f',b,o,float('nan'))
        self.reject(edit)

    def test_zero_weight_sum(self):
        def edit(d,b):
            a=d['accessors'][2];o=d['bufferViews'][a['bufferView']]['byteOffset'];struct.pack_into('<f',b,o,0)
        self.reject(edit)

    def test_duplicate_bone(self):
        self.reject(lambda d,b:d['skins'][0].update(joints=[1,1]))

    def test_unrelated_skeleton_root(self):
        self.reject(lambda d,b:d['skins'][0].update(skeleton=3))

    def test_missing_bind(self):
        self.reject(lambda d,b:d['skins'][0].pop('inverseBindMatrices'))

    def test_nonaffine_bind(self):
        def edit(d,b):
            a=d['accessors'][4];o=d['bufferViews'][a['bufferView']]['byteOffset'];struct.pack_into('<f',b,o+12,.3)
        self.reject(edit)

    def test_singular_bind(self):
        def edit(d,b):
            a=d['accessors'][4];o=d['bufferViews'][a['bufferView']]['byteOffset'];struct.pack_into('<f',b,o,0)
        self.reject(edit)

    def test_nonfinite_accessor_descriptor(self):
        d,b=fixture();d['accessors'][0]['min']=[0,0,float('nan')]
        with self.assertRaises(ValueError):pack(d,bytes(b))

    def test_bad_glb(self):
        with self.assertRaises(ValueError):compact_native_skin_palette(b'bad')

    def test_bad_index(self):
        def edit(d,b):
            a=d['accessors'][3];o=d['bufferViews'][a['bufferView']]['byteOffset'];struct.pack_into('<H',b,o,3)
        self.reject(edit)

    def test_animation_bad_output_layout(self):
        self.reject(lambda d,b:d.update(animations=[{'samplers':[{'input':0,'output':0}],'channels':[{'sampler':0,'target':{'node':0,'path':'rotation'}}]}]))

    def test_secondary_weights_rejected(self):
        self.reject(lambda d,b:d['meshes'][0]['primitives'][0]['attributes'].update(JOINTS_1=1,WEIGHTS_1=2))

    def test_node_cycle(self):
        self.reject(lambda d,b:d['nodes'][1].update(children=[0]))

    def test_external_buffer(self):
        self.reject(lambda d,b:d['buffers'][0].update(uri='other.bin'))

    def test_bad_stride(self):
        self.reject(lambda d,b:d['bufferViews'][0].update(byteStride=4))

    def test_forged_payload_length(self):
        d,b=fixture();a=bytearray(pack(d,bytes(b)));struct.pack_into('<I',a,8,123)
        with self.assertRaises(ValueError):compact_native_skin_palette(bytes(a))

if __name__=='__main__':unittest.main()
