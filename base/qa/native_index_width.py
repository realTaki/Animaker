"""Optional exact standard native GLB UInt32 -> UInt16 index storage.

Uses the deliberate narrow NativeGLB input contract. No default/exporter
mutation, no geometry simplification, no unqualified external references.
"""
from collections import defaultdict
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from native_skin_palette import NativeGLB, refs, require


def sha(data):
    return hashlib.sha256(data).hexdigest()


def align4(n):
    return (n+3)&~3


def zero_aligned_view_order(g):
    """Qualify actual declared binary order and only known zero padding."""
    d=g.doc;V=d['bufferViews']
    order=sorted(range(len(V)),key=lambda i:V[i].get('byteOffset',0));cursor=0
    for i in order:
        v=V[i];o=v.get('byteOffset',0)
        require(0<=o-cursor<=3 and not any(g.buf[cursor:o]),'Overlapping, nontrivial or nonzero inter-view gap')
        cursor=o+v['byteLength']
    n=d['buffers'][0]['byteLength']
    require(0<=n-cursor<=3 and not any(g.buf[cursor:]),'Unexpected final binary data')
    return order


def source_view_references(d):
    out=defaultdict(list)
    for i,a in enumerate(d['accessors']):out[a['bufferView']].append(('accessor',i))
    for i,im in enumerate(d.get('images',[])):out[im['bufferView']].append(('image',i))
    return out


def qualify_index_width(data):
    """Qualify exactly dedicated tight original unsigned 32-bit index views."""
    g=NativeGLB(data);d=g.doc;A=d['accessors'];V=d['bufferViews'];role=defaultdict(list)
    for o,k in refs(d):role[o[k]].append(k)
    vr=source_view_references(d)
    require(set(vr)==set(range(len(V))),'Orphan/unknown bufferView reference')
    order=zero_aligned_view_order(g)
    selected=[];seen=set()
    for mi,m in enumerate(d['meshes']):
        for pi,p in enumerate(m['primitives']):
            ai=p['indices'];a=A[ai];ct=a['componentType'];x=g.array(ai).ravel()
            lo=int(x.min());hi=int(x.max());n=len(x)
            require(ct in (5121,5123,5125) and 0<=lo<=hi<np.iinfo(x.dtype).max,'Forbidden native index sentinel')
            require(a.get('min',[lo])==[lo] and a.get('max',[hi])==[hi],'Index descriptor min/max differs from values')
            if ct!=5125 or hi>=65535:continue
            vi=a['bufferView'];v=V[vi]
            require(ai not in seen and role[ai]==['indices'] and vr[vi]==[('accessor',ai)],'Qualified-width index is aliased or used by non-index semantics')
            require(a['type']=='SCALAR' and a.get('byteOffset',0)==0 and not a.get('normalized',False) and v.get('target')==34963 and 'byteStride' not in v and v['byteLength']==4*n,'Qualified-width index view is not dedicated tight Uint32')
            require(np.array_equal(x,np.asarray(x,'<u2').astype('<u4')),'Index values do not survive narrowing')
            seen.add(ai);selected.append({'meshID':mi,'primitiveID':pi,'accessorID':ai,'bufferViewID':vi,'actualCount':n,'actualMinimum':lo,'actualMaximum':hi,'numericU32SHA256':sha(np.asarray(x,'<u4').tobytes()),'oldBytes':4*n,'newBytes':2*n})
    require(bool(selected),'No eligible dedicated UInt32 index stream')
    return g,selected,order,sorted(set(range(len(A)))-set(role))


def plan_index_width(data):
    g,rows,order,unused=qualify_index_width(data);d=deepcopy(g.doc)
    chosen={r['bufferViewID']:r for r in rows};size=0;payload={}
    for i in order:
        v=d['bufferViews'][i];size=align4(size);v['byteOffset']=size
        if i in chosen:
            r=chosen[i];a=r['accessorID'];v['byteLength']=r['newBytes'];d['accessors'][a]['componentType']=5123
            payload[i]=np.asarray(g.array(a),'<u2').tobytes()
        else:payload[i]=g.view(i)
        require(len(payload[i])==v['byteLength'],'Output view size mismatch')
        size+=v['byteLength']
    d['buffers'][0]['byteLength']=size
    j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8');j+=b' '*((-len(j))%4)
    binc=align4(size)
    header=struct.pack('<4sII',b'glTF',2,28+len(j)+binc)+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',binc,0x004e4942)
    def chunks():
        yield header;cursor=0
        for i in order:
            v=d['bufferViews'][i];yield b'\0'*(v['byteOffset']-cursor);yield payload[i];cursor=v['byteOffset']+len(payload[i])
        require(cursor==size,'BIN stream cursor mismatch');yield b'\0'*(binc-cursor)
    return g,d,rows,unused,chunks


def verify_index_width(g,d,rows,unused,result):
    q=NativeGLB(result)
    require(q.doc==d,'Repacked metadata not exact')
    chosen={r['bufferViewID']:r for r in rows};selected={r['accessorID'] for r in rows}
    for i,v in enumerate(g.doc['bufferViews']):
        if i in chosen:
            r=chosen[i];a=r['accessorID']
            require(q.array(a).dtype==np.dtype('<u2') and np.array_equal(g.array(a),q.array(a).astype('<u4')),'Narrowed original ordered index mismatch')
        else:require(g.view(i)==q.view(i),'Original nonselected view bytes changed')
    for i in range(len(g.doc['accessors'])):
        if i not in selected:require(g.array(i).tobytes()==q.array(i).tobytes(),'Original unselected typed accessor changed')
    # Original semantic document, including every unused accessor, differs only
    # in selected integer width and known byte layout.
    c=deepcopy(q.doc)
    for r in rows:c['accessors'][r['accessorID']]['componentType']=5125
    c['buffers']=deepcopy(g.doc['buffers']);c['bufferViews']=deepcopy(g.doc['bufferViews'])
    require(c==g.doc,'Unexpected original semantic metadata change')
    return {'candidateSHA256':sha(result),'candidateBytes':len(result),'selectedStreams':rows,
            'selectedLogicalByteSavings':sum(r['oldBytes']-r['newBytes'] for r in rows),
            'allOriginalAccessorAndViewIDsPreserved':True,'allOriginalUnusedAccessorsPreserved':len(unused),
            'allOriginalNumericIndicesAndUntouchedViewBytesExact':True}


def compact_native_index_width(data):
    """Return qualified exact new bytes and aggregate receipt; source unchanged."""
    g,d,rows,unused,chunks=plan_index_width(data)
    out=b''.join(chunks());r=verify_index_width(g,d,rows,unused,out);r['sourceSHA256']=sha(data);r['sourceBytes']=len(data)
    return out,r


def write_native_index_width(source,output):
    """Exclusively create an offline result with streamed known view chunks."""
    data=Path(source).read_bytes();g,d,rows,unused,chunks=plan_index_width(data)
    # Source is read before exclusive creation, which forbids overwrite.
    # A valid destination is still checked by independent exact native readback.
    target=Path(output)
    with target.open('xb') as f:
        for c in chunks():f.write(c)
    result=target.read_bytes();r=verify_index_width(g,d,rows,unused,result);r['sourceSHA256']=sha(data);r['sourceBytes']=len(data)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    print(json.dumps(write_native_index_width(a.source,a.output),indent=2))

if __name__=='__main__':main()
