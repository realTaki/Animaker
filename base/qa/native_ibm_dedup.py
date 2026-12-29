"""Optional exact native inverse-bind bufferView payload deduplication.

Narrow original dense NativeGLB schema, one identical complete ordered
joint/root/IBM domain with dedicated original source accessors/views. Retains
all original accessors and native skin/node IDs. Shared storage requires
copy-on-write before future mutation. No exporter/default/runtime change.
"""
from collections import defaultdict
from copy import deepcopy
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from native_skin_palette import NativeGLB, refs, require
from native_index_width import zero_aligned_view_order, source_view_references, align4, sha


def omit(d,key):
    return {k:v for k,v in d.items() if k!=key}


def qualify_native_ibm_dedup(data):
    """Qualify one complete exact original bind domain. No role dependency."""
    g=NativeGLB(data)
    d=g.doc;K=d['skins'];A=d['accessors'];V=d['bufferViews']
    require(len(K)>=2,'At least two distinct original native skin objects are required')
    require(all('inverseBindMatrices' in s and 'skeleton' in s for s in K),
            'Explicit original common skeleton and inverse-bind accessors required')
    roles=defaultdict(list)
    for obj,k in refs(d):
        roles[obj[k]].append(k)
    vr=source_view_references(d)
    require(set(vr)==set(range(len(V))),'Unknown or orphan source bufferView')
    order=zero_aligned_view_order(g)
    for m in d['meshes']:
        for p in m['primitives']:
            x=g.array(p['indices'])
            require(int(x.max())<np.iinfo(x.dtype).max,'Forbidden native index sentinel')
    unused=sorted(set(range(len(A)))-set(roles))
    skin0=K[0];canonical=skin0['inverseBindMatrices'];ca=A[canonical];cv=ca['bufferView']
    raw=g.view(cv);seen=set();rows=[]
    for sid,s in enumerate(K):
        ai=s['inverseBindMatrices'];a=A[ai];vi=a['bufferView'];v=V[vi]
        require(s['joints']==skin0['joints'] and s['skeleton']==skin0['skeleton'],
                'Original ordered joint/skeleton domain differs')
        require(ai not in seen and roles[ai]==['inverseBindMatrices'] and vr[vi]==[('accessor',ai)],
                'Selected original IBM accessor/view is not dedicated')
        require(a['componentType']==5126 and a['type']=='MAT4' and a['count']==len(s['joints'])
                and a.get('byteOffset',0)==0 and not a.get('normalized',False),
                'Original IBM descriptor is not a qualified tight Float32 MAT4')
        require(v['buffer']==0 and 'byteStride' not in v and 'target' not in v
                and v['byteLength']==a['count']*64,'Original IBM view is not a qualified tight matrix view')
        require(omit(a,'bufferView')==omit(ca,'bufferView'),
                'Same original accessor descriptor mismatch')
        require(omit(v,'byteOffset')==omit(V[cv],'byteOffset'),
                'Same original IBM view descriptor mismatch')
        require(g.view(vi)==raw and g.array(ai).tobytes()==raw and g.array(canonical).tobytes()==raw,
                'Actual original duplicate inverse-bind raw matrix bytes differ')
        seen.add(ai)
        rows.append({'skinID':sid,'originalAccessorID':ai,'originalViewID':vi,
                     'actualRawPayloadSHA256':sha(raw),'actualSourceNativeJointCount':a['count'],
                     'actualViewBytes':v['byteLength'],'actualCanonicalAccessorID':canonical,
                     'actualCanonicalViewID':cv,'isRedundantPayload':sid!=0})
    require(len({r['originalViewID'] for r in rows})==len(K),'Original IBM view already shared')
    return g,rows,order,unused


def plan_native_ibm_dedup(data):
    g,rows,order,unused=qualify_native_ibm_dedup(data)
    d=deepcopy(g.doc);V=d['bufferViews']
    canonical=rows[0]['originalViewID'];drop={r['originalViewID'] for r in rows if r['isRedundantPayload']}
    keep=[i for i in range(len(V)) if i not in drop]
    mapping={i:j for j,i in enumerate(keep)}
    for i in drop:
        mapping[i]=mapping[canonical]
    for a in d['accessors']:
        a['bufferView']=mapping[a['bufferView']]
    for im in d.get('images',[]):
        im['bufferView']=mapping[im['bufferView']]
    d['bufferViews']=[deepcopy(V[i]) for i in keep]
    size=0;layout=[]
    for i in order:
        if i in drop:
            continue
        v=d['bufferViews'][mapping[i]];size=align4(size);v['byteOffset']=size
        layout.append(i);size+=v['byteLength']
    d['buffers'][0]['byteLength']=size
    j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
    j+=b' '*((-len(j))%4)
    binc=align4(size)
    head=(struct.pack('<4sII',b'glTF',2,28+len(j)+binc)+struct.pack('<II',len(j),0x4e4f534a)
          +j+struct.pack('<II',binc,0x004e4942))
    def chunks():
        yield head
        cursor=0
        for i in layout:
            v=d['bufferViews'][mapping[i]]
            b=g.view(i)
            require(len(b)==v['byteLength'],'Output retained view length changed')
            yield b'\0'*(v['byteOffset']-cursor)
            yield b
            cursor=v['byteOffset']+len(b)
        require(cursor==size,'Output native BIN cursor mismatch')
        yield b'\0'*(binc-cursor)
    return g,d,rows,keep,mapping,unused,chunks


def verify_native_ibm_dedup(g,d,rows,keep,mapping,unused,result):
    """Independent paired native output proof; verify every original raw view."""
    q=NativeGLB(result)
    require(q.doc==d,'Output native document differs from planned standard layout')
    zero_aligned_view_order(q)
    old=g.doc
    require(len(old['accessors'])==len(q.doc['accessors']) and old['skins']==q.doc['skins']
            and old['nodes']==q.doc['nodes'],'Original native accessor/skin/node identities changed')
    canonical=rows[0]['originalViewID'];newcan=mapping[canonical]
    dropped=sorted(set(range(len(old['bufferViews'])))-set(keep))
    # Derive expected alias map independently from original retained unique
    # view list and qualified original per-skin accessor identity roster.
    independent={oldid:newid for newid,oldid in enumerate(keep)}
    for i in dropped:
        independent[i]=independent[canonical]
    require(mapping==independent and dropped==sorted(r['originalViewID'] for r in rows if r['isRedundantPayload']),
            'Unexpected duplicate original view mapping')
    for i in range(len(old['bufferViews'])):
        require(g.view(i)==q.view(independent[i]),'Original full view payload changed')
    for i in range(len(old['accessors'])):
        a=g.array(i);b=q.array(i)
        require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),
                'Original raw typed accessor bits changed')
    n=deepcopy(old)
    n['bufferViews']=[deepcopy(old['bufferViews'][i]) for i in keep]
    for i,v in enumerate(n['bufferViews']):
        v['byteOffset']=q.doc['bufferViews'][i]['byteOffset']
    for a in n['accessors']:
        a['bufferView']=independent[a['bufferView']]
    for im in n.get('images',[]):
        im['bufferView']=independent[im['bufferView']]
    n['buffers'][0]['byteLength']=q.doc['buffers'][0]['byteLength']
    require(n==q.doc,'Original metadata differs outside known bufferView ref/layout remap')
    ovr=source_view_references(old);nvr=source_view_references(q.doc)
    require(set(nvr)==set(range(len(q.doc['bufferViews']))),'Unexpected output view reference graph')
    expected=sorted(('accessor',r['originalAccessorID']) for r in rows)
    require(sorted(nvr[newcan])==expected,'Only original dedicated IBM accessor aliases may share this view')
    for k,used in nvr.items():
        if k!=newcan:
            require(sorted(used)==sorted(ovr[keep[k]]),'Unchanged original view reference graph differs')
    savings=sum(r['actualViewBytes'] for r in rows if r['isRedundantPayload'])
    require(old['buffers'][0]['byteLength']-q.doc['buffers'][0]['byteLength']==savings,
            'Original and candidate binary byte difference not exact duplicate IBM payload')
    return {'actualCandidateSHA256':sha(result),'actualCandidateFileBytes':len(result),
            'actualSourceBINBytes':old['buffers'][0]['byteLength'],
            'actualCandidateBINBytes':q.doc['buffers'][0]['byteLength'],
            'actualOriginalSkinCount':len(old['skins']),'actualCandidateSkinCount':len(q.doc['skins']),
            'actualOriginalAccessorCount':len(old['accessors']),'actualCandidateAccessorCount':len(q.doc['accessors']),
            'actualOriginalViewCount':len(old['bufferViews']),'actualCandidateViewCount':len(q.doc['bufferViews']),
            'actualOriginalSelectedExclusiveViewRoster':rows,'actualDroppedDuplicateOldViewIDs':dropped,
            'actualPreservedCanonicalOldViewID':canonical,'actualNewCanonicalViewID':newcan,
            'actualOriginalAllAccessorIDsRetained':True,'actualPreservedUnusedAccessorIDs':unused,
            'actualLogicalIBMByteSavings':savings,'actualOriginalAllNativeSkinIDsRetained':True,
            'actualOldViewToNewViewMapSHA256':sha(np.asarray([independent[i] for i in range(len(independent))],'<i8').tobytes()),
            'allOriginalRawAccessorBitsAndViewPayloadsExact':True,'copyOnWriteRequiredForSharedFutureEdits':True}


def finish(data,result,g,d,rows,keep,mapping,unused):
    r=verify_native_ibm_dedup(g,d,rows,keep,mapping,unused,result)
    r['actualSourceSHA256']=sha(data);r['actualSourceFileBytes']=len(data)
    return r


def compact_native_ibm_dedup(data):
    """Return exact separate candidate bytes and scalar custody receipt."""
    g,d,rows,keep,mapping,unused,chunks=plan_native_ibm_dedup(data)
    result=b''.join(chunks())
    return result,finish(data,result,g,d,rows,keep,mapping,unused)


def write_native_ibm_dedup(source,output):
    """Create a new offline native result exclusively; original untouched."""
    data=Path(source).read_bytes()
    g,d,rows,keep,mapping,unused,chunks=plan_native_ibm_dedup(data)
    p=Path(output)
    with p.open('xb') as f:
        for c in chunks():
            f.write(c)
    result=p.read_bytes()
    return finish(data,result,g,d,rows,keep,mapping,unused)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    print(json.dumps(write_native_ibm_dedup(a.source,a.output),indent=2))

if __name__=='__main__':
    main()
