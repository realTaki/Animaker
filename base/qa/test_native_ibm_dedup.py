"""Small analytic native storage API regressions; genuine role replay separate."""
from copy import deepcopy
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from native_skin_palette import NativeGLB,pack
from native_ibm_dedup import compact_native_ibm_dedup,write_native_ibm_dedup


def fixture(n=3):
    d={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0,3,4]}],
       'nodes':[{'children':[1,2]},{},{},{'mesh':0,'skin':0},{'mesh':1,'skin':1}],
       'meshes':[{'primitives':[{'attributes':{},'indices':None,'mode':4}]},{'primitives':[]}],
       'skins':[{'joints':[1,2],'skeleton':0,'inverseBindMatrices':None},
                {'joints':[1,2],'skeleton':0,'inverseBindMatrices':None}],
       'bufferViews':[],'accessors':[],'buffers':[{'byteLength':0}]}
    buf=bytearray()
    def add(x,typ,cmp):
        while len(buf)%4:
            buf.append(0)
        x=np.ascontiguousarray(x);i=len(d['bufferViews'])
        d['bufferViews'].append({'buffer':0,'byteOffset':len(buf),'byteLength':x.nbytes});buf.extend(x.tobytes())
        j=len(d['accessors']);d['accessors'].append({'bufferView':i,'componentType':cmp,'count':len(x),'type':typ});return j
    p=d['meshes'][0]['primitives'][0]
    xyz=np.zeros((n,3),'<f4');xyz[1]=[1,0,0];xyz[2]=[0,1,0]
    joints=np.zeros((n,4),'<u2');joints[:,0]=1
    weights=np.zeros((n,4),'<f4');weights[:,0]=1.
    p['attributes']['POSITION']=add(xyz,'VEC3',5126)
    p['attributes']['JOINTS_0']=add(joints,'VEC4',5123)
    p['attributes']['WEIGHTS_0']=add(weights,'VEC4',5126)
    p['indices']=add(np.array([0,1,2],'<u2'),'SCALAR',5123)
    d['meshes'][1]['primitives']=[deepcopy(p)]
    m=np.repeat(np.eye(4,dtype='<f4').reshape(1,16),2,axis=0)
    d['skins'][0]['inverseBindMatrices']=add(m,'MAT4',5126)
    d['skins'][1]['inverseBindMatrices']=add(m,'MAT4',5126)
    add(np.array([17.25],'<f4'),'SCALAR',5126)  # actual unused accessor must survive
    return d,buf


def glb(d,b):
    return pack(deepcopy(d),bytes(b))


class IBMDedupTests(unittest.TestCase):
    def reject(self,edit):
        d,b=fixture();edit(d,b)
        with self.assertRaises(ValueError):
            compact_native_ibm_dedup(glb(d,b))

    def test_complete_raw_accessor_and_native_identity(self):
        d,b=fixture();data=glb(d,b);out,r=compact_native_ibm_dedup(data)
        g=NativeGLB(data);q=NativeGLB(out)
        self.assertEqual(q.doc['skins'],g.doc['skins'])
        self.assertEqual(q.doc['nodes'],g.doc['nodes'])
        self.assertEqual(q.doc['meshes'],g.doc['meshes'])
        self.assertEqual(r['actualOriginalAccessorCount'],r['actualCandidateAccessorCount'])
        self.assertEqual(r['actualOriginalSkinCount'],r['actualCandidateSkinCount'])
        self.assertEqual(r['actualLogicalIBMByteSavings'],128)
        self.assertEqual(len(g.doc['bufferViews'])-len(q.doc['bufferViews']),1)
        self.assertEqual(q.doc['accessors'][4]['bufferView'],q.doc['accessors'][5]['bufferView'])
        self.assertEqual(r['actualPreservedUnusedAccessorIDs'],[6])
        for i in range(len(g.doc['accessors'])):
            self.assertEqual(g.array(i).tobytes(),q.array(i).tobytes())
        self.assertEqual(data,glb(d,b));self.assertTrue(r['copyOnWriteRequiredForSharedFutureEdits'])

    def test_exclusive_streaming_same_bytes_source_untouched(self):
        d,b=fixture();a=glb(d,b);pure,r=compact_native_ibm_dedup(a)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.glb';o=Path(t)/'b.glb';p.write_bytes(a)
            self.assertEqual(write_native_ibm_dedup(p,o),r);self.assertEqual(o.read_bytes(),pure)
            with self.assertRaises(FileExistsError):write_native_ibm_dedup(p,o)
            with self.assertRaises(FileExistsError):write_native_ibm_dedup(p,p)
            self.assertEqual(p.read_bytes(),a);self.assertEqual(o.read_bytes(),pure)

    def test_reject_single_skin(self):
        def edit(d,b):
            d['skins'].pop();d['nodes'].pop();d['scenes'][0]['nodes'].pop()
        self.reject(edit)

    def test_reject_different_ordered_joint_domain(self):
        self.reject(lambda d,b:d['skins'][1].update(joints=[2,1]))

    def test_reject_different_explicit_skeleton_root(self):
        self.reject(lambda d,b:d['skins'][1].update(skeleton=1))

    def test_reject_shared_original_accessor(self):
        self.reject(lambda d,b:d['skins'][1].update(inverseBindMatrices=4))

    def test_reject_shared_original_ibm_view(self):
        self.reject(lambda d,b:d['accessors'][5].update(bufferView=4))

    def test_reject_unreferenced_original_view(self):
        self.reject(lambda d,b:d['accessors'].pop())

    def test_reject_aliased_ibm_view_by_extra_accessor(self):
        self.reject(lambda d,b:d['accessors'].append(deepcopy(d['accessors'][5])))

    def test_reject_nonidentical_raw_bind_payload(self):
        def edit(d,b):
            o=d['bufferViews'][5]['byteOffset'];struct.pack_into('<f',b,o+48,0.125)
        self.reject(edit)

    def test_reject_signed_zero_payload_difference(self):
        def edit(d,b):
            o=d['bufferViews'][5]['byteOffset'];struct.pack_into('<I',b,o+4,0x80000000)
        self.reject(edit)

    def test_reject_different_accessor_metadata(self):
        self.reject(lambda d,b:d['accessors'][5].update(byteOffset=0))

    def test_reject_different_view_target(self):
        self.reject(lambda d,b:d['bufferViews'][5].update(target=34962))

    def test_reject_original_non_tight_ibm_stride(self):
        self.reject(lambda d,b:d['bufferViews'][5].update(byteStride=64))

    def test_reject_unsupported_original_extension(self):
        self.reject(lambda d,b:d.update(extensionsUsed=['EXT_unknown']))

    def test_reject_unverified_nested_reference(self):
        self.reject(lambda d,b:d['nodes'][3].update(extras={'hiddenAccessor':5}))

    def test_reject_dense_input_with_existing_sparse(self):
        self.reject(lambda d,b:d['accessors'][0].update(sparse={}))

    def test_reject_overlapping_original_view(self):
        self.reject(lambda d,b:d['bufferViews'][5].update(byteOffset=d['bufferViews'][4]['byteOffset']))

    def test_reject_nonzero_binary_gap(self):
        def edit(d,b):
            o=d['bufferViews'][6]['byteOffset'];b[o:o]=b'ABCD';d['bufferViews'][6]['byteOffset']+=4
        self.reject(edit)

    def test_reject_nonfinite_bind(self):
        def edit(d,b):
            o=d['bufferViews'][5]['byteOffset'];struct.pack_into('<f',b,o,float('nan'))
        self.reject(edit)

    def test_reject_malformed_joint_ids(self):
        def edit(d,b):
            o=d['bufferViews'][1]['byteOffset'];struct.pack_into('<H',b,o,65535)
        self.reject(edit)

    def test_reject_native_index_restart_sentinel_even_when_in_bound(self):
        d,b=fixture(n=65536)
        o=d['bufferViews'][3]['byteOffset'];struct.pack_into('<H',b,o+4,65535)
        with self.assertRaises(ValueError):
            compact_native_ibm_dedup(glb(d,b))

    def test_reject_already_compacted_source_alias(self):
        d,b=fixture();out,_=compact_native_ibm_dedup(glb(d,b))
        with self.assertRaises(ValueError):
            compact_native_ibm_dedup(out)

if __name__=='__main__':
    unittest.main()
