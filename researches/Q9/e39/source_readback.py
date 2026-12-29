"""Independent raw native readback, unchanged descriptors and buffer payload."""
from copy import deepcopy
from glb import GLB,S
import numpy as np,hashlib
def h(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def verify(g,c,qual,receipt):
    d=g.doc;e=c.doc;assert S(c.path)==receipt['actualCandidateSHA256']
    x,y=deepcopy(d),deepcopy(e);ai=qual['clipIndex'];sam=x['animations'][ai]['samplers'];sel=set(qual['eligibleSamplerIndices']);assert len(sel)==len(receipt['actualKeySelectionRows'])
    accs=set()
    for r in receipt['actualKeySelectionRows']:
        si=r['sampler'];assert si in sel;idx=np.array(r['retainedOriginalNativeKeyIndices']);assert len(idx)==qual['fixedRetainedKeysPerEligibleChannel']and idx[0]==0 and idx[-1]==qual['originalKeysPerEligibleChannel']-1 and np.all(np.diff(idx)>0)
        for k,hh in [('input','retainedRawTimeSHA256'),('output','retainedRawValueSHA256')]:
            a=sam[si][k];accs.add(a);assert c.array(a).tobytes()==g.array(a)[idx].tobytes()and h(c.array(a))==r[hh]
            src=x['accessors'][a];dst=y['accessors'][a];assert dst['count']==len(idx)
            for axis,op in [('min',np.min),('max',np.max)]:
                if axis in src:assert dst[axis]==op(c.array(a),axis=0).tolist()
            for k1 in ('count','min','max'):src.pop(k1,None);dst.pop(k1,None)
    views={d['accessors'][a]['bufferView']for a in accs};assert sorted(views)==receipt['actualChangedBufferViews']
    for a in range(len(d['accessors'])):
        if a not in accs:assert g.rawsig(a)==c.rawsig(a)
    for i in range(len(d['bufferViews'])):
        x['bufferViews'][i].pop('byteOffset',None);y['bufferViews'][i].pop('byteOffset',None)
        if i in views:
            x['bufferViews'][i].pop('byteLength');y['bufferViews'][i].pop('byteLength')
        else:assert g.view(i)==c.view(i)
    for z in [x,y]:z['buffers'][0].pop('byteLength')
    assert x==y
    return {'actualAllSourceNoneditedArrayBytesAndDescriptorsExact':True,'actualAllOtherNativeJsonExactExceptBufferOffsetsAndSelectedCountsMinMax':True,'actualSelectedRawKeyBytesExact':True,'actualAllSourceClipBindingsInterpolationAndEndpointsExact':True,'actualSelectedAccessorCount':len(accs),'actualUnchangedAccessorCount':len(d['accessors'])-len(accs),'actualUnchangedBufferViewCount':len(d['bufferViews'])-len(views)}
