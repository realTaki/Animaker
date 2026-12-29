"""Optional exact dense Float32 morph -> standard sparse GLB storage.

Preserve every stored IEEE bit, including signed zeros. Input uses the unchanged
narrow dense NativeGLB contract. Sparse output decoding is separate and never
relaxes the palette or index input qualification. No exporter default.
"""
from collections import defaultdict
from copy import deepcopy
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from native_skin_palette import NativeGLB, TYPE, WIDTH, obj, bad_constant, keys, ref, integer, require
from native_index_width import zero_aligned_view_order, source_view_references, align4, sha


def qualify_sparse_morph(data):
    """Known native dense target ownership and exact bit-level sparse savings."""
    g=NativeGLB(data);d=g.doc
    zero_aligned_view_order(g)
    V=d['bufferViews'];A=d['accessors'];vr=source_view_references(d)
    # All original views, even unreferenced ones, are preserved except the
    # selected target-exclusive view. NativeGLB rejects unknown ref schemas.
    targetmap={};other=set()
    for m in d['meshes']:
        for p in m['primitives']:
            other.update(p['attributes'].values());other.add(p['indices'])
            indices=g.array(p['indices'])
            require(int(indices.max())<np.iinfo(indices.dtype).max,'Forbidden native index sentinel')
            for t in p.get('targets',[]):
                for semantic,i in t.items():targetmap.setdefault(i,[]).append(semantic)
    for s in d['skins']:other.add(s['inverseBindMatrices'])
    for a in d.get('animations',[]):
        for s in a['samplers']:other.update((s['input'],s['output']))
    require(not set(targetmap)&other,'Morph accessor also used by non-target semantics')
    sel={}
    for i in targetmap:
        # Actual source replay qualifies POSITION/NORMAL only. Keep other or
        # mixed native target semantics in their original dense representation.
        if not set(targetmap[i])<= {'POSITION','NORMAL'}:continue
        a=A[i];vi=a['bufferView'];v=V[vi];n=a['count']
        if a['componentType']!=5126 or a['type']!='VEC3' or a.get('normalized',False) or a.get('byteOffset',0)!=0:continue
        if v.get('byteStride',12)!=12 or v['byteLength']!=n*12 or vr[vi]!=[('accessor',i)]:continue
        raw=g.array(i);require(raw.dtype==np.dtype('<f4') and raw.shape==(n,3) and raw.tobytes()==g.view(vi),'Dedicated raw morph row mismatch')
        nonzero=(raw.view('<u4')!=0).any(1);nz=int(nonzero.sum())
        ct=5121 if n<=256 else 5123 if n<=65536 else 5125
        ibytes=np.dtype(TYPE[ct]).itemsize
        new=align4(nz*ibytes)+nz*12
        if n*12-new<256:continue
        sel[i]={'accessor':i,'view':vi,'rows':n,'bitNonzeroRows':nz,'signedZeroOnlyRows':int((nonzero&~(raw!=0).any(1)).sum()),
                'indexType':ct,'denseBytes':12*n,'sparseBytesWithIndexAlignment':new,'sourceRawSHA256':sha(raw.tobytes())}
    require(bool(sel),'No qualified morph target saving at least256 payload bytes')
    return g,sel


class SparseResultReader:
    """Independent typed decoder for actual new narrow sparse morph output.

    This parser verifies chunks, bounds, typed accessors and dedicated sparse
    ranges. Full semantic proof is supplied by verify_sparse_morph against
    the separately validated original dense source, not arbitrary sparse assets.
    """
    def __init__(self,data):
        require(isinstance(data,bytes) and len(data)>=28 and data[:8]==b'glTF\x02\0\0\0' and struct.unpack_from('<I',data,8)[0]==len(data),'Invalid GLB2 header')
        n,t=struct.unpack_from('<II',data,12)
        require(n%4==0 and t==0x4e4f534a and n+28<=len(data),'Invalid JSON chunk')
        self.doc=json.loads(data[20:20+n],object_pairs_hook=obj,parse_constant=bad_constant);json.dumps(self.doc,allow_nan=False)
        m,k=struct.unpack_from('<II',data,20+n)
        require(m%4==0 and k==0x004e4942 and 28+n+m==len(data),'Invalid BIN')
        self.buf=data[28+n:];d=self.doc
        require(len(d['buffers'])==1,'One embedded buffer required')
        keys(d['buffers'][0],'byteLength',('byteLength',));size=integer(d['buffers'][0]['byteLength'],1)
        require(0<=len(self.buf)-size<=3,'Malformed BIN padding')
        for v in d['bufferViews']:
            keys(v,'buffer byteOffset byteLength byteStride target',('buffer','byteLength'))
            o=integer(v.get('byteOffset',0));q=integer(v['byteLength'],1)
            require(type(v['buffer']) is int and v['buffer']==0 and o%4==0 and o+q<=size,'Invalid view range')
            if 'byteStride' in v:require(type(v['byteStride']) is int and 4<=v['byteStride']<=252 and v['byteStride']%4==0,'Invalid view stride')
        zero_aligned_view_order(self)
        self._view_uses=defaultdict(list)
        for i,a in enumerate(d['accessors']):
            if 'bufferView'in a:self._view_uses[ref(a['bufferView'],len(d['bufferViews']))].append(('dense',i))
            if 'sparse'in a:
                z=a['sparse'];keys(z,'count indices values',('count','indices','values'))
                for role in ('indices','values'):
                    desc=z[role];keys(desc,'bufferView componentType' if role=='indices' else 'bufferView',('bufferView',))
                    vi=ref(desc['bufferView'],len(d['bufferViews']));self._view_uses[vi].append((role,i))
        for i,m0 in enumerate(d.get('images',[])):self._view_uses[ref(m0['bufferView'],len(d['bufferViews']))].append(('image',i))

    def view(self,i):
        v=self.doc['bufferViews'][i];o=v.get('byteOffset',0);return self.buf[o:o+v['byteLength']]

    def raw_view(self,i,dt,n,w,off=0,tight=False):
        v=self.doc['bufferViews'][ref(i,len(self.doc['bufferViews']))];dt=np.dtype(dt);size=dt.itemsize*w;stride=v.get('byteStride',size)
        require(n>0 and off>=0 and off%dt.itemsize==0 and stride>=size and stride%dt.itemsize==0 and off+(n-1)*stride+size<=v['byteLength'],'Invalid typed range')
        if tight:require(off==0 and 'byteStride' not in v and 'target' not in v and v['byteLength']==n*size,'Sparse range is not dedicated and tightly packed')
        return np.ndarray((n,w),dtype=dt,buffer=self.buf,offset=v.get('byteOffset',0)+off,strides=(stride,dt.itemsize)).copy()

    def array(self,i):
        a=self.doc['accessors'][ref(i,len(self.doc['accessors']))]
        keys(a,'bufferView byteOffset componentType count min max normalized type sparse',('componentType','count','type'))
        require(a['componentType'] in TYPE and a['type'] in WIDTH and (a['type']!='MAT4' or a['componentType']==5126),'Unsupported typed layout')
        dt=np.dtype(TYPE[a['componentType']]);n=integer(a['count'],1);w=WIDTH[a['type']]
        sparse='sparse' in a
        if 'bufferView' in a:
            require(not sparse,'Sparse overlay on a dense view is outside this exact implicit-zero output scope')
            z=self.raw_view(a['bufferView'],dt,n,w,integer(a.get('byteOffset',0)))
        else:
            require(a['componentType']==5126 and a['type']=='VEC3' and not a.get('normalized',False) and 'byteOffset' not in a,'Only implicit-zero Float32 VEC3 morph output is supported')
            z=np.zeros((n,w),dtype=dt)
        if sparse:
            s=a['sparse'];cnt=integer(s['count'],1);require(cnt<=n,'Invalid sparse count')
            iv=s['indices'];vv=s['values'];ct=iv.get('componentType')
            require(ct in (5121,5123,5125),'Invalid sparse index component type')
            ii=iv['bufferView'];vi=vv['bufferView']
            require(self._view_uses[ii]==[('indices',i)] and self._view_uses[vi]==[('values',i)] and ii!=vi,'Sparse output ranges aliased')
            ids=self.raw_view(ii,TYPE[ct],cnt,1,tight=True).ravel().astype(np.int64)
            require(ids.min()>=0 and ids.max()<n and np.all(np.diff(ids)>0),'Sparse indices not strictly increasing and in bounds')
            val=self.raw_view(vi,dt,cnt,w,tight=True)
            z[ids]=val
        require(np.isfinite(z).all(),'Nonfinite reconstructed accessor')
        return z


def pack_sparse(d,buf):
    # Exact author e41 JSON convention. Dense prior source guard already
    # checked all numeric fields, allow_nan remains deliberately false.
    d['buffers'][0]['byteLength']=len(buf)
    j=json.dumps(d,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('utf-8')
    j+=b' '*((-len(j))%4);buf+=b'\0'*((-len(buf))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(buf),0x004e4942)+buf


def compact_native_sparse_morph(data):
    """Repack eligible target views, decode all original typed values bitwise.

    A target-only accessor may be shared among several known actual morph
    destinations, but its view must be solely that accessor and not an
    image/non-target reference. No numerical cutoff or sparsifying geometry.
    """
    g,sel=qualify_sparse_morph(data);d=g.doc;z=deepcopy(d)
    removed={v['view']for v in sel.values()}
    for i in sel:
        a=z['accessors'][i];a.pop('bufferView');a.pop('byteOffset',None)
    views=[];new=bytearray();remap={}
    def add(b,template=None):
        while len(new)%4:new.append(0)
        v=deepcopy(template)if template is not None else {'buffer':0}
        v['byteOffset']=len(new);v['byteLength']=len(b);i=len(views);views.append(v);new.extend(b)
        return i
    for i,v in enumerate(d['bufferViews']):
        if i not in removed:remap[i]=add(g.view(i),v)
    # Only standard known input buffer references; all original accessor IDs
    # and owner bindings remain fixed. Do not drop unused original views.
    for a in z['accessors']:
        if 'bufferView'in a:a['bufferView']=remap[a['bufferView']]
    for im in z.get('images',[]):im['bufferView']=remap[im['bufferView']]
    for i,r in sel.items():
        raw=g.array(i);ids=np.flatnonzero((raw.view('<u4')!=0).any(1));require(len(ids)==r['bitNonzeroRows'],'Sparse row census changed')
        if not len(ids):continue
        ct=r['indexType'];ib=np.ascontiguousarray(ids,TYPE[ct]).tobytes();db=np.ascontiguousarray(raw[ids]).tobytes()
        vi=add(ib);vv=add(db);z['accessors'][i]['sparse']={'count':len(ids),'indices':{'bufferView':vi,'componentType':ct},'values':{'bufferView':vv}}
    z['bufferViews']=views;out=pack_sparse(z,bytes(new));q=SparseResultReader(out)
    require(q.doc==z,'Sparse result metadata readback mismatch')
    require(len(q.doc['accessors'])==len(d['accessors']),'Original accessor roster changed')
    for i,a in enumerate(d['accessors']):
        old=g.array(i);v=q.array(i)
        require(old.dtype==v.dtype and old.shape==v.shape and old.tobytes()==v.tobytes(),'Original raw typed accessor bits changed')
        o=deepcopy(a);n=deepcopy(q.doc['accessors'][i])
        if i in sel:
            for k in ('bufferView','byteOffset','sparse'):o.pop(k,None);n.pop(k,None)
            require(o==n,'Selected target semantic descriptor changed')
        else:
            o['bufferView']=remap[o['bufferView']];require(o==n,'Original nonselected descriptor changed')
    for i,v in remap.items():
        require(g.view(i)==q.view(v),'Original nonselected view bytes changed')
        a=deepcopy(d['bufferViews'][i]);b=deepcopy(q.doc['bufferViews'][v]);a.pop('byteOffset',None);b.pop('byteOffset',None);require(a==b,'Original unrelated view descriptor changed')
    original=deepcopy(d);result=deepcopy(q.doc)
    for k in ('bufferViews','buffers','accessors'):original.pop(k);result.pop(k)
    for im in original.get('images',[]):im['bufferView']=remap[im['bufferView']]
    require(original==result,'Original non-storage semantics changed')
    return out,{'sourceSHA256':sha(data),'candidateSHA256':sha(out),'sourceBytes':len(data),'candidateBytes':len(out),
                'convertedTargets':list(sel.values()),'allOriginalAccessorRawBitsExact':len(d['accessors']),
                'allUnselectedViewBytesExact':len(remap),'selectedDenseBytes':sum(r['denseBytes']for r in sel.values()),
                'selectedSparseBytesWithIndexAlignment':sum(r['sparseBytesWithIndexAlignment']for r in sel.values()),
                'implicitZeroTargets':sum(r['bitNonzeroRows']==0 for r in sel.values()),'allOriginalAccessorIDsAndNativeSemanticsExact':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    out,receipt=compact_native_sparse_morph(a.source.read_bytes())
    with a.output.open('xb') as f:f.write(out)
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
