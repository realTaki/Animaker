"""Analytic API guards only; real role replay is separate."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from native_skin_palette import NativeGLB,pack
from native_index_width import compact_native_index_width,write_native_index_width
from native_sparse_morph import compact_native_sparse_morph,SparseResultReader,pack_sparse


def fixture(n=64,wide=True,unused='accessor'):
    d={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0,3]}],
       'nodes':[{'children':[1,2]},{},{},{'mesh':0,'skin':0}],
       'meshes':[{'primitives':[{'attributes':{},'indices':None,'mode':4,'targets':[]}]}],
       'skins':[{'joints':[1,2],'skeleton':0,'inverseBindMatrices':None}],
       'bufferViews':[],'accessors':[],'buffers':[{'byteLength':0}]}
    b=bytearray()
    def add(x,typ,cmp,target=None):
        while len(b)%4:b.append(0)
        x=np.ascontiguousarray(x)
        i=len(d['bufferViews']);v={'buffer':0,'byteOffset':len(b),'byteLength':x.nbytes}
        if target is not None:v['target']=target
        d['bufferViews'].append(v);b.extend(x.tobytes())
        j=len(d['accessors']);d['accessors'].append({'bufferView':i,'componentType':cmp,'count':len(x),'type':typ});return j
    p=d['meshes'][0]['primitives'][0]
    xyz=np.zeros((n,3),'<f4');xyz[1]=[1,0,0];xyz[2]=[0,1,0]
    p['attributes']['POSITION']=add(xyz,'VEC3',5126,34962)
    j=np.zeros((n,4),'<u2');w=np.zeros((n,4),'<f4');w[:,0]=1.
    p['attributes']['JOINTS_0']=add(j,'VEC4',5123,34962);p['attributes']['WEIGHTS_0']=add(w,'VEC4',5126,34962)
    p['indices']=add(np.array([0,1,2],'<u4' if wide else '<u2'),'SCALAR',5125 if wide else 5123,34963)
    d['skins'][0]['inverseBindMatrices']=add(np.repeat(np.eye(4,dtype='<f4').reshape(1,16),2,axis=0),'MAT4',5126)
    delta=np.zeros((n,3),'<f4');delta[1,0]=np.float32(.3);delta[2,1]=np.float32(-0.);delta[3,2]=np.nextafter(np.float32(0),np.float32(1))
    p['targets'].append({'POSITION':add(delta,'VEC3',5126,34962)})
    p['targets'].append({'POSITION':add(np.zeros_like(delta),'VEC3',5126,34962)})
    if unused:
        i=add(np.array([19.25],'<f4'),'SCALAR',5126)
        if unused=='orphan':d['accessors'].pop()
    return d,b


def source(d,b):return pack(copy.deepcopy(d),bytes(b))


class IndexTests(unittest.TestCase):
    def reject(self,modify,**kwargs):
        d,b=fixture(**kwargs);modify(d,b)
        with self.assertRaises(ValueError):compact_native_index_width(source(d,b))

    def test_numeric_sequence_and_other_views_exact(self):
        d,b=fixture();a=source(d,b);x,r=compact_native_index_width(a);g=NativeGLB(a);h=NativeGLB(x)
        self.assertEqual(r['selectedLogicalByteSavings'],6);self.assertEqual(h.array(3).dtype,np.dtype('<u2'));np.testing.assert_array_equal(g.array(3),h.array(3))
        self.assertEqual(r['allOriginalUnusedAccessorsPreserved'],1);self.assertEqual(len(g.doc['accessors']),len(h.doc['accessors']))
        for i in range(len(g.doc['bufferViews'])):
            if i!=3:self.assertEqual(g.view(i),h.view(i))
        self.assertEqual(a,source(d,b))

    def test_shared_index_accessor_rejected(self):
        self.reject(lambda d,b:d['meshes'][0]['primitives'].append(copy.deepcopy(d['meshes'][0]['primitives'][0])))

    def test_aliased_index_view_rejected(self):
        self.reject(lambda d,b:d['accessors'].append(copy.deepcopy(d['accessors'][3])))

    def test_orphan_view_rejected(self):
        self.reject(lambda d,b:None,unused='orphan')

    def test_no_eligible_uint32_rejected(self):
        self.reject(lambda d,b:None,wide=False)

    def test_index_metadata_minmax_mismatch(self):
        self.reject(lambda d,b:d['accessors'][3].update(max=[3]))

    def test_bad_index_view_target(self):
        self.reject(lambda d,b:d['bufferViews'][3].pop('target'))

    def test_unknown_extension_rejected(self):
        self.reject(lambda d,b:d.update(extensionsUsed=['KHR_unknown']))

    def test_invalid_restart_sentinel(self):
        def edit(d,b):struct.pack_into('<H',b,d['bufferViews'][3]['byteOffset']+4,65535)
        self.reject(edit,n=65536,wide=False)

    def test_max_uint16_reserved_value_no_downcast(self):
        def edit(d,b):struct.pack_into('<I',b,d['bufferViews'][3]['byteOffset']+8,65535)
        self.reject(edit,n=65536)

    def test_max_qualified_uint16_value(self):
        d,b=fixture(n=65535);struct.pack_into('<I',b,d['bufferViews'][3]['byteOffset']+8,65534)
        a=source(d,b);out,r=compact_native_index_width(a)
        self.assertEqual(int(NativeGLB(out).array(3).max()),65534)
        self.assertEqual(r['selectedStreams'][0]['actualMaximum'],65534)

    def test_nonzero_binary_gap_rejected(self):
        def edit(d,b):
            n=d['bufferViews'][-1]['byteOffset'];b[n:n]=b'ABCD';d['bufferViews'][-1]['byteOffset']+=4
        self.reject(edit)

    def test_exclusive_streaming_and_unchanged_source(self):
        d,b=fixture();a=source(d,b);pure,r=compact_native_index_width(a)
        with tempfile.TemporaryDirectory()as t:
            p=Path(t)/'a.glb';q=Path(t)/'b.glb';p.write_bytes(a)
            out=write_native_index_width(p,q)
            self.assertEqual(out,r);self.assertEqual(q.read_bytes(),pure);self.assertEqual(p.read_bytes(),a)
            with self.assertRaises(FileExistsError):write_native_index_width(p,q)
            with self.assertRaises(FileExistsError):write_native_index_width(p,p)
            self.assertEqual(q.read_bytes(),pure);self.assertEqual(p.read_bytes(),a)


class SparseTests(unittest.TestCase):
    def reject(self,modify,**kwargs):
        d,b=fixture(**kwargs);modify(d,b)
        with self.assertRaises(ValueError):compact_native_sparse_morph(source(d,b))

    def candidate(self):
        d,b=fixture();a=source(d,b);out,r=compact_native_sparse_morph(a)
        return d,b,a,out,r

    def test_signed_zero_subnormal_and_implicit_zero_exact(self):
        d,b,a,out,r=self.candidate();g=NativeGLB(a);h=SparseResultReader(out)
        self.assertEqual(r['implicitZeroTargets'],1);self.assertEqual(len(r['convertedTargets']),2)
        self.assertEqual(r['convertedTargets'][0]['bitNonzeroRows'],3);self.assertEqual(r['convertedTargets'][0]['signedZeroOnlyRows'],1)
        self.assertEqual(int(h.array(5).view('<u4')[2,1]),0x80000000);self.assertEqual(int(h.array(5).view('<u4')[3,2]),1)
        for i in range(len(g.doc['accessors'])):self.assertEqual(g.array(i).tobytes(),h.array(i).tobytes())
        self.assertNotIn('sparse',h.doc['accessors'][6]);self.assertNotIn('bufferView',h.doc['accessors'][6])
        self.assertEqual(a,source(d,b))

    def test_preserve_original_unused_view(self):
        d,b=fixture(unused='orphan');a=source(d,b);g=NativeGLB(a);v=g.view(len(g.doc['bufferViews'])-1)
        out,r=compact_native_sparse_morph(a);h=SparseResultReader(out)
        self.assertIn(v,[h.view(i)for i in range(len(h.doc['bufferViews']))])
        self.assertEqual(r['allUnselectedViewBytesExact'],6)

    def test_alias_target_non_target_semantics_rejected(self):
        self.reject(lambda d,b:d['meshes'][0]['primitives'][0]['attributes'].update(NORMAL=5))

    def test_shared_target_view_not_converted(self):
        d,b=fixture();d['accessors'].append(copy.deepcopy(d['accessors'][5]))
        a=source(d,b);out,r=compact_native_sparse_morph(a);h=SparseResultReader(out);g=NativeGLB(a)
        self.assertEqual([x['accessor']for x in r['convertedTargets']],[6])
        self.assertEqual(h.array(5).tobytes(),g.array(5).tobytes())

    def test_unqualified_tangent_target_preserved_dense(self):
        d,b=fixture()
        t=d['meshes'][0]['primitives'][0]['targets'][0]
        t['TANGENT']=t.pop('POSITION')
        a=source(d,b);out,r=compact_native_sparse_morph(a);g=NativeGLB(a);h=SparseResultReader(out)
        self.assertEqual([x['accessor']for x in r['convertedTargets']],[6])
        self.assertIn('bufferView',h.doc['accessors'][5]);self.assertNotIn('sparse',h.doc['accessors'][5])
        self.assertEqual(g.array(5).tobytes(),h.array(5).tobytes())

    def test_mixed_position_tangent_target_kept_dense(self):
        d,b=fixture();t=d['meshes'][0]['primitives'][0]['targets'][0];t['TANGENT']=t['POSITION']
        a=source(d,b);out,r=compact_native_sparse_morph(a);g=NativeGLB(a);h=SparseResultReader(out)
        self.assertEqual([x['accessor']for x in r['convertedTargets']],[6])
        self.assertIn('bufferView',h.doc['accessors'][5])
        self.assertEqual(g.array(5).tobytes(),h.array(5).tobytes())

    def test_no_meaningful_sparse_payload_saving(self):
        self.reject(lambda d,b:None,n=8)

    def test_input_existing_sparse_rejected(self):
        self.reject(lambda d,b:d['accessors'][5].update(sparse={}))

    def test_unknown_extension_rejected(self):
        self.reject(lambda d,b:d.update(extensionsUsed=['EXT_unknown']))

    def test_nonfinite_delta_rejected(self):
        def edit(d,b):struct.pack_into('<f',b,d['bufferViews'][5]['byteOffset'],float('nan'))
        self.reject(edit)

    def test_nonzero_unknown_binary_gap_rejected(self):
        def edit(d,b):
            o=d['bufferViews'][-1]['byteOffset'];b[o:o]=b'ABCD';d['bufferViews'][-1]['byteOffset']+=4
        self.reject(edit)

    def edited_decode(self,modify):
        _,_,_,out,_=self.candidate();v=SparseResultReader(out);d=copy.deepcopy(v.doc);buf=bytearray(v.buf[:d['buffers'][0]['byteLength']])
        modify(d,buf)
        out=pack_sparse(d,bytes(buf))
        with self.assertRaises(ValueError):SparseResultReader(out).array(5)

    def test_sparse_count_zero_rejected(self):
        self.edited_decode(lambda d,b:d['accessors'][5]['sparse'].update(count=0))

    def test_sparse_index_out_of_bounds_rejected(self):
        def edit(d,b):
            ix=d['accessors'][5]['sparse']['indices']['bufferView'];o=d['bufferViews'][ix]['byteOffset'];b[o+2]=64
        self.edited_decode(edit)

    def test_sparse_index_order_duplicate_rejected(self):
        def edit(d,b):
            ix=d['accessors'][5]['sparse']['indices']['bufferView'];o=d['bufferViews'][ix]['byteOffset'];b[o+1]=b[o]
        self.edited_decode(edit)

    def test_sparse_view_alias_rejected(self):
        def edit(d,b):s=d['accessors'][5]['sparse'];s['values']['bufferView']=s['indices']['bufferView']
        self.edited_decode(edit)

    def test_sparse_invalid_index_dtype(self):
        self.edited_decode(lambda d,b:d['accessors'][5]['sparse']['indices'].update(componentType=5126))

    def test_sparse_dense_overlay_rejected(self):
        self.edited_decode(lambda d,b:d['accessors'][5].update(bufferView=0))

    def test_sparse_implicit_nonfloat_rejected(self):
        self.edited_decode(lambda d,b:d['accessors'][5].update(componentType=5123))

    def test_sparse_uint16_large_row_support(self):
        d,b=fixture(n=257);a=source(d,b);out,r=compact_native_sparse_morph(a)
        self.assertEqual(r['convertedTargets'][0]['indexType'],5123)
        self.assertEqual(SparseResultReader(out).array(5).tobytes(),NativeGLB(a).array(5).tobytes())

if __name__=='__main__':unittest.main()
