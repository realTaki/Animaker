"""Independent actual native candidate append-only/source/allowed basis proof."""
from source import *
from copy import deepcopy
def check(p,z,c,params,m,rec):
 a=deepcopy(p.doc);b=deepcopy(m.doc)
 nb=a['buffers'][0]['byteLength'];assert p.file.bin[:nb]==m.file.bin[:nb]
 assert len(b['accessors'])==len(a['accessors'])+2 and len(b['bufferViews'])==len(a['bufferViews'])+2
 new=b['meshes'][0]['primitives'][0]['targets'].pop();tag=b['meshes'][0]['extras']['targetNames'].pop();assert tag==rec['actualNativeAddedTargetName'] and b['meshes'][0]['weights'].pop()==0 and new==rec['actualNewNativeAccessorIDs']
 for attr in ('POSITION','NORMAL'):
    arr=np.stack([p.array(z['primitive']['targets'][z['names'].index(k)][attr])for k in c['basis']]);v=np.einsum('i,ijk->jk',params,arr);v[~z['footMask'][z['inv']]]=0.;v=np.asarray(v,'<f4')
    assert m.array(new[attr]).astype('<f4').tobytes()==v.tobytes()
 b['accessors']=b['accessors'][:len(a['accessors'])];b['bufferViews']=b['bufferViews'][:len(a['bufferViews'])];b['buffers'][0]['byteLength']=nb
 assert a==b
 return {'actualAllOriginalRawBinaryPrefixExact':True,'actualSource98NativeTargetsAndAllOriginalMetadataExact':True,'actualOnlyAllowedNewNativeMorphPAndNExact':True,'actualOutsideOriginalFootSupportDeltaZero':True,'actualPreservedOriginalNativeIAndSkinRig':True}
