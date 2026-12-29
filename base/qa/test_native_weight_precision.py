"""Analytic guard/API fixtures only; native source parity is separate."""
import copy
import json
import struct
import tempfile
from pathlib import Path
import unittest
import numpy as np

from native_sparse_morph import SparseResultReader
from native_weight_precision import quantize_weight_rows, compact_native_weight_precision, write_native_weight_precision


def fixture():
    d={'asset':{'version':'2.0'},'bufferViews':[],'accessors':[]}
    b=bytearray()
    def view(data,target=None):
        b.extend(b'\0'*((-len(b))%4));v={'buffer':0,'byteOffset':len(b),'byteLength':len(data)}
        if target is not None:v['target']=target
        i=len(d['bufferViews']);d['bufferViews'].append(v);b.extend(data);return i
    def typed(data,ct,typ,target=None):
        vi=view(data.tobytes(),target);i=len(d['accessors'])
        d['accessors'].append({'bufferView':vi,'componentType':ct,'count':len(data),'type':typ});return i
    P=np.array([[0,0,0],[1,0,0],[0,1,0]],'<f4')
    at={'POSITION':typed(P,5126,'VEC3',34962),'NORMAL':typed(np.tile(np.array([0,0,1],'<f4'),(3,1)),5126,'VEC3',34962)}
    for k in range(4):at[f'TEXCOORD_{k}']=typed(np.array([[0,0],[1,0],[0,1]],'<f4'),5126,'VEC2',34962)
    at['JOINTS_0']=typed(np.tile(np.arange(4,dtype='<u2'),(3,1)),5123,'VEC4',34962)
    at['WEIGHTS_0']=typed(np.array([[.5,.5,0,0],[1,1e-9,0,0],[.25,.25,.25,.25]],'<f4'),5126,'VEC4',34962)
    at['_SOURCE_VERTEX_ID']=typed(np.arange(3,dtype='<u4'),5125,'SCALAR',34962)
    ii=typed(np.arange(3,dtype='<u4'),5125,'SCALAR',34963)
    idx=view(np.array([1],dtype='u1').tobytes());val=view(np.array([[.01,0,0]],'<f4').tobytes())
    pt=len(d['accessors']);d['accessors'].append({'componentType':5126,'count':3,'type':'VEC3',
                     'sparse':{'count':1,'indices':{'bufferView':idx,'componentType':5121},'values':{'bufferView':val}}})
    nt=typed(np.zeros((3,3),'<f4'),5126,'VEC3')
    ib=typed(np.tile(np.eye(4,dtype='<f4').reshape(1,16),(4,1)),5126,'MAT4')
    times=typed(np.array([0,1],'<f4'),5126,'SCALAR')
    rot=typed(np.array([[0,0,0,1],[0,0,1,0]],'<f4'),5126,'VEC4')
    im=view(b'fixture image bytes')
    d.update({'nodes':[{'name':'root','children':[1,2,3]},{'name':'j1'},{'name':'j2'},{'name':'j3'},{'name':'mesh','mesh':0,'skin':0}],
              'meshes':[{'name':'m','weights':[0.0],'extras':{'source_uv_set_names':['u0','u1','u2','u3'],'targetNames':['morph']},
                         'primitives':[{'attributes':at,'indices':ii,'material':0,'targets':[{'POSITION':pt,'NORMAL':nt}]}]}],
              'scenes':[{'nodes':[0,4]}],'scene':0,'skins':[{'joints':[0,1,2,3],'skeleton':0,'inverseBindMatrices':ib}],
              'animations':[{'name':'a','samplers':[{'input':times,'output':rot,'interpolation':'LINEAR'}],
                             'channels':[{'sampler':0,'target':{'node':1,'path':'rotation'}}]}],
              'materials':[{'pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1]},'normalTexture':
                   {'index':0,'texCoord':0,'extensions':{'KHR_texture_transform':{'offset':[0,0],'scale':[1,1]}}}}],
              'images':[{'bufferView':im,'mimeType':'image/png'}],'textures':[{'source':0}],
              'extensionsUsed':['KHR_texture_transform'],'buffers':[{'byteLength':len(b)}]})
    b.extend(b'\0'*((-len(b))%4));d['buffers'][0]['byteLength']=len(b)
    return d,bytes(b)


def encode(d,b):
    j=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*((-len(j))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b


class NativeWeightPrecisionTests(unittest.TestCase):
    def test_two_explicit_precisions_and_bits_retained(self):
        d,b=fixture();source=encode(d,b);g=SparseResultReader(source);wi=d['meshes'][0]['primitives'][0]['attributes']['WEIGHTS_0'];W=g.array(wi)
        for bits,typ in [(8,'u1'),(16,'<u2')]:
            out,r=compact_native_weight_precision(source,bits);n=SparseResultReader(out);Q=n.array(wi)
            self.assertEqual(Q.dtype,np.dtype(typ));np.testing.assert_array_equal(Q>0,W>0)
            np.testing.assert_array_equal(Q.sum(1),(1<<bits)-1);self.assertTrue(n.doc['accessors'][wi]['normalized'])
            self.assertEqual(len(n.doc['bufferViews']),len(g.doc['bufferViews']))
            for i in range(len(g.doc['accessors'])):
                if i!=wi:self.assertEqual(g.array(i).tobytes(),n.array(i).tobytes())
            self.assertEqual(r['actualWeightOriginalBytes'],W.nbytes);self.assertTrue(r['allOtherSemanticMetadataExact'])

    def test_tiny_slot_survives_and_stable_tie(self):
        a=np.array([[1,1e-12,0,0],[.25,.25,.25,.25]],'<f4')
        z=quantize_weight_rows(a,8);self.assertEqual(z[0].tolist(),[254,1,0,0]);self.assertEqual(z[1].tolist(),[64,64,64,63])
        self.assertEqual(quantize_weight_rows(a,16)[0].tolist(),[65534,1,0,0])

    def test_independent_two_slot_optimum(self):
        w=np.array([[.333333,.666667,0,0]],'<f4');z=quantize_weight_rows(w,8)[0]
        target=w.astype(float)/w.sum(dtype=float)*255
        score=[float(np.sum((np.array([i,255-i,0,0])-target)**2))for i in range(1,255)]
        self.assertEqual(z[0],1+int(np.argmin(score)))

    def invalid_row(self,value,bits=8):
        with self.assertRaises(ValueError):quantize_weight_rows(np.asarray(value),bits)

    def test_invalid_bits(self):self.invalid_row(np.array([[1,0,0,0]],'<f4'),12)
    def test_boolean_bits(self):self.invalid_row(np.array([[1,0,0,0]],'<f4'),True)
    def test_no_float64_implicit_conversion(self):self.invalid_row(np.array([[1,0,0,0]],'<f8'))
    def test_wrong_row_shape(self):self.invalid_row(np.array([[1,0,0]],'<f4'))
    def test_empty(self):self.invalid_row(np.zeros((0,4),'<f4'))
    def test_negative(self):self.invalid_row(np.array([[1,.01,-.01,0]],'<f4'))
    def test_nonfinite(self):self.invalid_row(np.array([[1,np.nan,0,0]],'<f4'))
    def test_invalid_sum(self):self.invalid_row(np.array([[.5,0,0,0]],'<f4'))
    def test_zero_row(self):self.invalid_row(np.zeros((1,4),'<f4'))

    def reject(self,mutator):
        d,b=fixture();mutator(d)
        with self.assertRaises(ValueError):compact_native_weight_precision(encode(d,b),16)
    def test_unknown_extension(self):self.reject(lambda d:d['extensionsUsed'].append('UNSUPPORTED'))
    def test_unknown_metadata_reference(self):self.reject(lambda d:d['nodes'][0].update({'extras':{'accessor':7}}))
    def test_weight_accessor_alias_other_semantic(self):self.reject(lambda d:d['animations'][0]['samplers'][0].update(output=7))
    def test_duplicate_weight_view_alias(self):self.reject(lambda d:d['accessors'][3].update(bufferView=7))
    def test_extra_weight_domain(self):self.reject(lambda d:d['meshes'][0]['primitives'][0]['attributes'].update(WEIGHTS_1=7))
    def test_unskinned_mesh_share(self):self.reject(lambda d:d['nodes'][1].update(mesh=0))
    def test_double_owner(self):self.reject(lambda d:d['nodes'][1].update(mesh=0,skin=0))
    def test_unknown_accessor_descriptor(self):self.reject(lambda d:d['accessors'][7].update(extras={'revision':1}))
    def test_source_already_normalized(self):self.reject(lambda d:d['accessors'][7].update(normalized=True))
    def test_weight_stride_rejected(self):self.reject(lambda d:d['bufferViews'][7].update(byteStride=16))
    def test_bad_original_skin_joint_reference(self):self.reject(lambda d:d['skins'][0]['joints'].append(10))
    def test_unsupported_animation_interpolation(self):self.reject(lambda d:d['animations'][0]['samplers'][0].update(interpolation='STEP'))
    def test_sparse_nonmorph_rejected(self):self.reject(lambda d:d['meshes'][0]['primitives'][0]['attributes'].update(NORMAL=d['meshes'][0]['primitives'][0]['targets'][0]['POSITION']))
    def test_unknown_normal_texture_field(self):self.reject(lambda d:d['materials'][0]['normalTexture'].update(something=2))
    def test_disagreeing_source_lineage_group_rejected(self):
        d,b=fixture();wi=d['meshes'][0]['primitives'][0]['attributes']['_SOURCE_VERTEX_ID']
        v=d['bufferViews'][d['accessors'][wi]['bufferView']];q=bytearray(b)
        q[v['byteOffset']:v['byteOffset']+12]=np.array([0,0,2],'<u4').tobytes()
        with self.assertRaises(ValueError):compact_native_weight_precision(encode(d,bytes(q)),8)
    def test_missing_original_schema_key_fails_closed(self):
        self.reject(lambda d:d.pop('accessors'))
    def test_unknown_array_schema_fails_closed(self):
        self.reject(lambda d:d.update(nodes=None))
    def test_exclusive_destination_never_clobber(self):
        d,b=fixture();src=encode(d,b)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'source.glb';q=Path(t)/'out.glb';p.write_bytes(src)
            write_native_weight_precision(p,q,16);original=q.read_bytes()
            with self.assertRaises(FileExistsError):write_native_weight_precision(p,q,8)
            self.assertEqual(q.read_bytes(),original);self.assertEqual(p.read_bytes(),src)
            with self.assertRaises(FileExistsError):write_native_weight_precision(p,p,8)
            self.assertEqual(p.read_bytes(),src)


if __name__=='__main__':unittest.main()
