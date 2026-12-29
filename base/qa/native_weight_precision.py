"""Optional explicit lossy U8/U16 normalized native WEIGHTS_0 storage.

Narrow standard single mesh/primitive/skin source with dedicated embedded
views, known texture transform and implicit-zero sparse POSITION/NORMAL
targets. Reuses existing typed sparse decoder; no parser/default changes.
"""
from collections import Counter
from copy import deepcopy
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from native_skin_palette import require,keys,ref,integer,arr,scalar_tree
from native_sparse_morph import SparseResultReader
from native_index_width import sha,zero_aligned_view_order


def precision_max(bits):
    require(type(bits) is int and bits in (8,16),'Choose an explicit integer precision 8 or 16')
    return (1<<bits)-1


def quantize_weight_rows(weights,bits):
    """Minimize separable integer squared error at exact simplex/positive support."""
    maximum=precision_max(bits);W=np.asarray(weights)
    require(W.dtype==np.dtype('<f4') and W.ndim==2 and W.shape[1]==4 and len(W)>0,
            'Expected explicit nonempty Float32 VEC4 source rows')
    require(np.isfinite(W).all() and W.min()>=0 and W.max()<=1 and
            np.allclose(W.sum(1,dtype=float),1,rtol=0,atol=2e-7),
            'Expected source-qualified finite nonnegative Float32 unit rows')
    w=W.astype(float);w/=w.sum(1,keepdims=True);q=w*maximum
    lo=(w>0).astype(np.int64);a=np.maximum(np.floor(q).astype(np.int64),lo)
    remain=maximum-a.sum(1)
    for direction in (1,-1):
        while True:
            r=np.flatnonzero(remain*direction>0)
            if not len(r):break
            av=a[r];z=q[r];valid=(lo[r]>0) if direction>0 else (av>lo[r])
            delta=2*direction*(av-z)+1;delta[~valid]=np.inf
            k=delta.argmin(1)
            require(np.isfinite(delta[np.arange(len(r)),k]).all(),'No feasible support-preserving simplex allocation')
            a[r,k]+=direction;remain[r]-=direction
    require(np.all(a.sum(1)==maximum) and np.array_equal(a>0,w>0),'Integer simplex/support mismatch')
    inc=2*(a-q)+1;dec=-2*(a-q)+1
    for i in range(4):
        for j in range(4):
            if i==j:continue
            good=(a[:,i]>lo[:,i])&(lo[:,j]>0)
            require(np.all((dec[:,i]+inc[:,j])[good]>=-1e-9),'Nonoptimal one-unit transfer in constrained simplex')
    return a.astype('u1' if bits==8 else '<u2')


def _typed(g,i,ct,typ,count=None):
    a=g.doc['accessors'][ref(i,len(g.doc['accessors']))]
    require(a['componentType']==ct and a['type']==typ and
            (count is None or a['count']==count),'Unexpected native typed semantic')
    return g.array(i)


def _finite_scalar_list(x,n=None):
    require(isinstance(x,list) and (n is None or len(x)==n) and
            all(type(v) in (int,float) and np.isfinite(v) for v in x),'Invalid finite numeric metadata')


def _qualify_native_layout(data,bits=None):
    # Deliberately exact restricted schema: no unknown extension, custom data
    # reference, generic sparse overlay or aliased view. All unselected payloads
    # remain immutable. This does not replace a full standard glTF validator.
    g=SparseResultReader(data);d=g.doc
    root='asset bufferViews accessors nodes meshes scenes scene skins animations materials images textures extensionsUsed buffers'
    keys(d,root,root.split());keys(d['asset'],'generator version',('version',))
    require(d['asset']['version']=='2.0' and d['extensionsUsed']==['KHR_texture_transform'],
            'Only original qualified standard texture-transform source layout supported')
    if 'generator'in d['asset']:require(isinstance(d['asset']['generator'],str),'Invalid asset generator')
    A=d['accessors'];V=d['bufferViews'];order=zero_aligned_view_order(g)
    require(set(g._view_uses)==set(range(len(V))) and all(len(v)==1 for v in g._view_uses.values()),
            'All embedded view references must be known, exclusive and retained')
    for v in V:
        keys(v,'buffer byteOffset byteLength target',('buffer','byteOffset','byteLength'))
    require(len(d['meshes'])==len(d['skins'])==len(d['materials'])==len(d['images'])==len(d['textures'])==len(d['scenes'])==1,
            'Qualified layout requires single mesh/skin/material/image/texture/scene')
    require(d['scene']==0 and type(d['scene']) is int,'Invalid scene')
    ns=arr(d['nodes'])
    require(len(ns)>1,'Expected original skinned node and joints')
    mesh=d['meshes'][0];keys(mesh,'extras name primitives weights',('extras','primitives','weights'))
    if 'name'in mesh:require(isinstance(mesh['name'],str),'Invalid mesh name')
    keys(mesh['extras'],'source_uv_set_names targetNames',('source_uv_set_names','targetNames'))
    require(all(isinstance(n,str) for n in arr(mesh['extras']['source_uv_set_names'])) and
            len(mesh['extras']['source_uv_set_names'])==4,'Expected original four UV semantic labels')
    require(len(mesh['primitives'])==1,'Single original triangle primitive required')
    p=mesh['primitives'][0];keys(p,'attributes indices material targets mode',('attributes','indices','material','targets'))
    require(p.get('mode',4)==4 and type(p.get('mode',4)) is int and ref(p['material'],1)==0,'Only original native triangles/material')
    at=p['attributes'];sem={'POSITION':(5126,'VEC3'),'NORMAL':(5126,'VEC3'),'JOINTS_0':(5123,'VEC4'),
                           '_SOURCE_VERTEX_ID':(5125,'SCALAR'),**{f'TEXCOORD_{k}':(5126,'VEC2')for k in range(4)}}
    require(set(at)==set(sem)|{'WEIGHTS_0'},'Exact known native single four-slot semantic domain required')
    wi=ref(at['WEIGHTS_0'],len(A));wa=A[wi];wt=5126 if bits is None else (5121 if bits==8 else 5123)
    keys(wa,'componentType count type bufferView normalized',('componentType','count','type','bufferView'))
    require(set(wa)==({'componentType','count','type','bufferView'}|({'normalized'} if bits is not None else set())),
            'Weight accessor must be dedicated tight source or exact normalized integer output')
    require(wa['componentType']==wt and wa['type']=='VEC4' and
            wa.get('normalized',False)==(bits is not None),'Unsupported original/output weight format')
    vi=ref(wa['bufferView'],len(V));W=g.array(wi);n=len(W)
    require(g._view_uses[vi]==[('dense',wi)] and V[vi].get('target')==34962 and
            W.nbytes==V[vi]['byteLength'] and W.tobytes()==g.view(vi),'Weight source must be a dedicated original tight view')
    if bits is None:
        require(W.dtype==np.dtype('<f4') and W.min()>=0 and W.max()<=1 and
                np.allclose(W.sum(1,dtype=float),1,rtol=0,atol=2e-7),'Invalid original Float32 weight simplex')
    else:
        require(wa['normalized'] is True and np.all(W.sum(1,dtype=np.int64)==precision_max(bits)),
                'Invalid native normalized integer output sum')
    use=Counter(ref(i,len(A))for i in at.values())
    for k,(ct,typ) in sem.items():
        i=at[k];a=A[i];_typed(g,i,ct,typ,n)
        require('bufferView'in a and 'sparse'not in a and not a.get('normalized',False)
                and V[a['bufferView']].get('target')==34962,'Invalid native nonweight vertex storage')
    ii=ref(p['indices'],len(A));index=_typed(g,ii,5125,'SCALAR').ravel()
    require(index.size%3==0 and index.max()<n and not A[ii].get('normalized',False)
            and V[A[ii]['bufferView']].get('target')==34963,'Invalid native original triangles')
    use[ii]+=1
    targets=arr(p['targets']);names=arr(mesh['extras']['targetNames']);_finite_scalar_list(mesh['weights'],len(targets))
    require(len(names)==len(targets) and all(isinstance(v,str)for v in names),'Original morph target labels mismatch')
    for t in targets:
        keys(t,'POSITION NORMAL',('POSITION','NORMAL'))
        for i in t.values():
            i=ref(i,len(A));_typed(g,i,5126,'VEC3',n);use[i]+=1
    skin=d['skins'][0];keys(skin,'inverseBindMatrices joints name skeleton',('inverseBindMatrices','joints','skeleton'))
    if 'name'in skin:require(isinstance(skin['name'],str),'Invalid native skin name')
    js=[ref(i,len(ns))for i in arr(skin['joints'])];require(js and len(set(js))==len(js),'Invalid original joint domain')
    ref(skin['skeleton'],len(ns));ib=ref(skin['inverseBindMatrices'],len(A));_typed(g,ib,5126,'MAT4',len(js));use[ib]+=1
    J=g.array(at['JOINTS_0']);P=g.array(at['POSITION'])
    require(J.max()<len(js),'Original joint slots outside skin palette')
    lineage=g.array(at['_SOURCE_VERTEX_ID']).ravel()
    _,first,inverse=np.unique(lineage,return_index=True,return_inverse=True)
    require(np.array_equal(P,P[first][inverse]) and np.array_equal(J,J[first][inverse]) and
            np.array_equal(W,W[first][inverse]),'Original physical duplicate source rows disagree in P/J/W')
    owners=[];children=[]
    for i,node in enumerate(ns):
        keys(node,'name children rotation scale translation mesh skin',('name',))
        require(isinstance(node['name'],str),'Invalid node name')
        if 'mesh'in node or 'skin'in node:
            require('mesh'in node and 'skin'in node and ref(node['mesh'],1)==0 and ref(node['skin'],1)==0,
                    'Unexpected source mesh sharing/unskinned owner')
            owners.append(i)
        for k,l in (('rotation',4),('scale',3),('translation',3)):
            if k in node:_finite_scalar_list(node[k],l)
        cs=[ref(x,len(ns))for x in arr(node.get('children',[]))]
        require(i not in cs and len(set(cs))==len(cs),'Invalid original node references')
        children.extend(cs)
    require(len(owners)==1 and len(set(children))==len(children),'Expected distinct original source node ownership')
    scene=d['scenes'][0];keys(scene,'nodes',('nodes',))
    roots=[ref(i,len(ns))for i in arr(scene['nodes'])]
    require(roots and len(set(roots))==len(roots) and not set(roots)&set(children),'Invalid scene roots')
    # Disallow unreachable/cyclic original graph without a new parser policy.
    reached=set();stack=roots[:]
    while stack:
        i=stack.pop();require(i not in reached,'Original graph re-entry/cycle');reached.add(i);stack.extend(ns[i].get('children',[]))
    require(reached==set(range(len(ns))),'Unreachable native original node')
    for anim in arr(d['animations']):
        keys(anim,'name samplers channels',('name','samplers','channels'))
        require(isinstance(anim['name'],str),'Invalid animation name')
        ss=arr(anim['samplers']);chs=arr(anim['channels']);require(ss and chs,'Empty animation')
        for s in ss:
            keys(s,'input interpolation output',('input','interpolation','output'))
            require(s['interpolation']=='LINEAR','Only qualified original LINEAR source animation layout')
            inp=ref(s['input'],len(A));out=ref(s['output'],len(A));times=_typed(g,inp,5126,'SCALAR').ravel()
            require(times[0]>=0 and np.all(np.diff(times)>0),'Invalid original animation times')
            use.update((inp,out))
        for c in chs:
            keys(c,'sampler target',('sampler','target'));s=ss[ref(c['sampler'],len(ss))]
            target=c['target'];keys(target,'node path',('node','path'));ref(target['node'],len(ns))
            require(target['path'] in ('rotation','translation','scale'),'Unexpected animation reference domain')
            _typed(g,s['output'],5126,'VEC4' if target['path']=='rotation' else 'VEC3',A[s['input']]['count'])
    require(use[wi]==1 and set(use)==set(range(len(A))),'Weight semantic alias or unused/unknown original accessor')
    mat=d['materials'][0];keys(mat,'doubleSided name normalTexture pbrMetallicRoughness',('normalTexture','pbrMetallicRoughness'))
    if 'name'in mat:require(isinstance(mat['name'],str),'Invalid material name')
    if 'doubleSided'in mat:require(type(mat['doubleSided']) is bool,'Invalid material sidedness')
    mr=mat['pbrMetallicRoughness'];keys(mr,'baseColorFactor metallicFactor roughnessFactor')
    for k,v in mr.items():_finite_scalar_list(v if k=='baseColorFactor' else [v],4 if k=='baseColorFactor' else 1)
    tex=mat['normalTexture'];keys(tex,'index texCoord extensions',('index','texCoord','extensions'))
    ref(tex['index'],1);ref(tex['texCoord'],4)
    ext=tex['extensions'];keys(ext,'KHR_texture_transform',('KHR_texture_transform',))
    tt=ext['KHR_texture_transform'];keys(tt,'offset scale rotation texCoord')
    for k,v in tt.items():
        if k=='texCoord':ref(v,4)
        else:_finite_scalar_list(v if k!='rotation' else [v],2 if k!='rotation' else 1)
    t=d['textures'][0];keys(t,'source',('source',));ref(t['source'],1)
    im=d['images'][0];keys(im,'bufferView mimeType name',('bufferView','mimeType'))
    require(im['mimeType'] in ('image/png','image/jpeg'),'Only embedded original PNG/JPEG image')
    if 'name'in im:require(isinstance(im['name'],str),'Invalid image name')
    ref(im['bufferView'],len(V))
    # Actual all typed accessors decoded, including sparse implicit-zero P/N.
    morph_indices={i for t in targets for i in t.values()}
    for i,a in enumerate(A):
        require('sparse'not in a or i in morph_indices,'Unsupported sparse non-morph accessor')
        require(i==wi or not a.get('normalized',False),'Unexpected normalized nonweight accessor')
        g.array(i)
    return g,wi,vi,W,order


def _qualify(data,bits=None):
    try:
        return _qualify_native_layout(data,bits)
    except (KeyError,IndexError,TypeError,AttributeError,struct.error,OverflowError) as exc:
        raise ValueError('Malformed or unsupported qualified native source layout') from exc


def compact_native_weight_precision(data,bits):
    """Explicitly choose 8 or 16; return separate native bytes + exact custody receipt."""
    precision_max(bits);g,wi,vi,W,order=_qualify(data);Q=quantize_weight_rows(W,bits)
    d=deepcopy(g.doc);d['accessors'][wi]['componentType']=5121 if bits==8 else 5123
    d['accessors'][wi]['normalized']=True;buf=bytearray()
    for i in order:
        buf.extend(b'\0'*((-len(buf))%4));v=d['bufferViews'][i]
        payload=Q.tobytes() if i==vi else g.view(i)
        v['byteOffset']=len(buf);v['byteLength']=len(payload);buf.extend(payload)
    buf.extend(b'\0'*((-len(buf))%4));d['buffers'][0]['byteLength']=len(buf)
    js=json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();js+=b' '*((-len(js))%4)
    out=struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+bytes(buf)
    q,wi2,vi2,Z,order2=_qualify(out,bits)
    require(wi==wi2 and vi==vi2 and order==order2 and q.doc==d and Z.tobytes()==Q.tobytes(),
            'Native integer output layout or values mismatch')
    require(np.array_equal(Z>0,W>0),'Original positive support changed')
    restored=deepcopy(q.doc);restored['accessors'][wi]=g.doc['accessors'][wi];restored['buffers']=g.doc['buffers']
    restored['bufferViews']=g.doc['bufferViews'];require(restored==g.doc,'Original nonweight semantic descriptor changed')
    require(all(g.view(i)==q.view(i)for i in range(len(g.doc['bufferViews']))if i!=vi),'Original nonweight view bytes changed')
    require(all(g.array(i).tobytes()==q.array(i).tobytes()for i in range(len(g.doc['accessors']))if i!=wi),
            'Original nonweight typed accessor bits changed')
    normalized=W.astype(float);normalized/=normalized.sum(1,keepdims=True);err=abs(Z.astype(float)/precision_max(bits)-normalized)
    return out,{'sourceSHA256':sha(data),'candidateSHA256':sha(out),'sourceBytes':len(data),'candidateBytes':len(out),
                'actualWeightAccessor':wi,'actualWeightView':vi,'actualWeightRows':len(W),'precisionBits':bits,
                'actualWeightOriginalBytes':W.nbytes,'actualWeightIntegerBytes':Q.nbytes,
                'actualWeightIntegerSHA256':sha(Q.tobytes()),'actualExactPositiveSlotsAndIntegerSum':True,
                'allOriginalNonweightViewsAndTypedAccessorsBitExact':True,'allOtherSemanticMetadataExact':True,
                'actualRowL1ErrorMeanMax':[float(err.sum(1).mean()),float(err.sum(1).max())]}


def write_native_weight_precision(source,output,bits):
    """Write exclusively to a separate path; never overwrite the editable F32 source."""
    out,receipt=compact_native_weight_precision(Path(source).read_bytes(),bits)
    with Path(output).open('xb') as f:f.write(out)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('output')
    p.add_argument('--bits',type=int,choices=(8,16),required=True);a=p.parse_args()
    print(json.dumps(write_native_weight_precision(a.source,a.output,a.bits),indent=2))
