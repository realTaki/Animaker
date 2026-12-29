"""Optional offline GLB2 palette repack from real Q9/e33, deliberately narrow schema.

No runtime/default mutation. Refuse unqualified inputs rather than silently
discarding influences, shared mesh semantics or unknown reference domains.
"""
from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np

TYPE={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
# Deliberately reject MAT2/MAT3 (their padded layouts are not implemented).
WIDTH={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
MAX_PALETTE=128
MAX_SKINS=32


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(x, allowed, required=()):
    require(isinstance(x, dict) and set(x)<=set(allowed.split()) and set(required)<=set(x),
            'Unsupported or missing schema fields')


def ref(x, n):
    require(type(x) is int and 0<=x<n, 'Invalid array reference')
    return x


def integer(x, lower=0):
    require(type(x) is int and x>=lower, 'Invalid integer')
    return x


def arr(x):
    require(isinstance(x,list), 'Expected JSON array')
    return x


def obj(pairs):
    d={}
    for k,v in pairs:
        require(k not in d, 'Duplicate JSON key')
        d[k]=v
    return d


def bad_constant(x):
    raise ValueError('Nonfinite JSON constant '+x)


def scalar_tree(x):
    """Known unrelated semantic metadata may only contain typed scalar arrays."""
    if isinstance(x,list):
        for v in x:
            scalar_tree(v)
    else:
        require(type(x) in (str,bool,int,float) and
                (type(x) is not float or np.isfinite(x)), 'Invalid metadata scalar')


def extras(x, context):
    # Explicit source semantic metadata roster from Q9/e33. Unknown private
    # reference domains or extensions are not accepted by this repacker.
    if context=='node':
        keys(x,'character hairChains headSocket inkOutline lidInkContact morphClearance name rimHalf role side targetNames')
        for k,v in x.items():
            if k=='hairChains':
                for h in arr(v):
                    keys(h,'centers front name',('centers','front','name'))
                    for item in h.values(): scalar_tree(item)
            elif k in ('lidInkContact','morphClearance'):
                keys(v,'correctedOverlaps maximum poses raised' if k=='lidInkContact'
                     else 'changed clippedSamples deepest')
                for item in v.values(): scalar_tree(item)
            else: scalar_tree(v)
    elif context=='mesh':
        keys(x,'targetNames')
        for v in x.values(): scalar_tree(v)
    elif context=='primitive':
        keys(x,'outerCount controlLandmarkLoops controlQuadCount level realMeshEdgeLoops restControlCount semanticLoops units')
        for k,v in x.items():
            if k in ('controlLandmarkLoops','realMeshEdgeLoops','semanticLoops'):
                keys(v,'Auricle.L Auricle.R Nasal.tip Oral.seam Orbit.L Orbit.R')
                for item in v.values(): scalar_tree(item)
            else: scalar_tree(v)


class NativeGLB:
    def __init__(self, data):
        require(isinstance(data,bytes) and len(data)>=28, 'Invalid GLB header')
        require(data[:8]==b'glTF\x02\0\0\0' and struct.unpack_from('<I',data,8)[0]==len(data),
                'Invalid GLB2 length/version')
        n,t=struct.unpack_from('<II',data,12)
        require(n%4==0 and t==0x4e4f534a and n+28<=len(data), 'Invalid JSON chunk')
        self.doc=json.loads(data[20:20+n],object_pairs_hook=obj,parse_constant=bad_constant)
        # Python JSON may accept overflow like 1e999. Check every number.
        json.dumps(self.doc,allow_nan=False)
        m,k=struct.unpack_from('<II',data,20+n)
        require(m%4==0 and k==0x004e4942 and 28+n+m==len(data), 'Invalid embedded BIN chunk')
        self.buf=data[28+n:]
        self._cache={}
        self.validate()

    def view(self,i):
        v=self.doc['bufferViews'][i];o=v.get('byteOffset',0)
        return self.buf[o:o+v['byteLength']]

    def array(self,i):
        if i not in self._cache:
            a=self.doc['accessors'][i];v=self.doc['bufferViews'][a['bufferView']]
            t=np.dtype(TYPE[a['componentType']]);n=WIDTH[a['type']]
            a0=np.ndarray((a['count'],n),dtype=t,buffer=self.buf,
                          offset=v.get('byteOffset',0)+a.get('byteOffset',0),
                          strides=(v.get('byteStride',n*t.itemsize),t.itemsize)).copy()
            a0.setflags(write=False)
            self._cache[i]=a0
        return self._cache[i]

    def validate(self):
        d=self.doc
        keys(d,'asset scene scenes nodes meshes materials accessors bufferViews buffers skins animations extensionsUsed images samplers textures',
             ('asset','scene','scenes','nodes','meshes','accessors','bufferViews','buffers','skins'))
        keys(d['asset'],'version generator copyright minVersion',('version',))
        require(d['asset']['version']=='2.0' and d['asset'].get('minVersion','2.0')=='2.0','GLB2 only')
        require(set(arr(d.get('extensionsUsed',[])))<= {'KHR_materials_unlit'},'Unsupported extension')
        require(len(arr(d['buffers']))==1,'One embedded buffer required')
        keys(d['buffers'][0],'byteLength',('byteLength',))
        size=integer(d['buffers'][0]['byteLength'],1)
        require(0<=len(self.buf)-size<=3, 'BIN length mismatch')
        for v in arr(d['bufferViews']):
            keys(v,'buffer byteOffset byteLength byteStride target',('buffer','byteLength'))
            require(v['buffer']==0 and type(v['buffer']) is int,'External buffer')
            off=integer(v.get('byteOffset',0));n=integer(v['byteLength'],1)
            require(off+n<=size and off%4==0,'Invalid view offset/length')
            if 'byteStride' in v:
                s=integer(v['byteStride'],4);require(s<=252 and s%4==0,'Invalid stride')
            if 'target' in v: require(v['target'] in (34962,34963),'Unknown buffer target')
        A=arr(d['accessors']);V=d['bufferViews']
        for i,a in enumerate(A):
            keys(a,'bufferView byteOffset componentType count min max normalized type',('bufferView','componentType','count','type'))
            v=V[ref(a['bufferView'],len(V))]
            require(a['componentType'] in TYPE and a['type'] in WIDTH,'Unsupported accessor layout')
            dt=np.dtype(TYPE[a['componentType']]);width=WIDTH[a['type']];item=dt.itemsize*width
            require(a['type']!='MAT4' or a['componentType']==5126,'Float32 matrix only')
            n=integer(a['count'],1);off=integer(a.get('byteOffset',0));stride=v.get('byteStride',item)
            require(off%dt.itemsize==0 and stride>=item and stride%dt.itemsize==0 and off+(n-1)*stride+item<=v['byteLength'], 'Invalid accessor bounds')
            if 'normalized' in a: require(type(a['normalized']) is bool and (not a['normalized'] or a['componentType'] in (5120,5121,5122,5123)), 'Invalid normalization')
            for k in ('min','max'):
                if k in a:require(len(arr(a[k]))==width,'Invalid accessor bounds descriptor');scalar_tree(a[k])
            require(np.isfinite(self.array(i)).all(),'Nonfinite accessor')
        N=arr(d['nodes']);M=arr(d['meshes']);K=arr(d['skins'])
        require(bool(K),'No skin')
        textures=arr(d.get('textures',[]));samplers=arr(d.get('samplers',[]));images=arr(d.get('images',[]));materials=arr(d.get('materials',[]))
        for s in samplers:keys(s,'magFilter minFilter wrapS wrapT')
        for im in images:
            keys(im,'bufferView mimeType name',('bufferView','mimeType'))
            ref(im['bufferView'],len(V));require(im['mimeType'] in ('image/png','image/jpeg'),'Unsupported embedded image')
        for t in textures:
            keys(t,'source sampler name',('source',));ref(t['source'],len(images))
            if 'sampler'in t:ref(t['sampler'],len(samplers))
        for m in materials:
            keys(m,'name doubleSided pbrMetallicRoughness extensions')
            if 'extensions'in m:require(m['extensions']=={'KHR_materials_unlit':{}} and 'KHR_materials_unlit' in d.get('extensionsUsed',[]),'Unsupported material extension')
            p=m.get('pbrMetallicRoughness',{})
            keys(p,'baseColorTexture baseColorFactor metallicFactor roughnessFactor')
            if 'baseColorTexture'in p:
                t=p['baseColorTexture'];keys(t,'index texCoord',('index',));ref(t['index'],len(textures))
                if 'texCoord'in t:integer(t['texCoord'])
        parent={}
        for i,n in enumerate(N):
            keys(n,'children extras mesh name rotation scale skin translation weights matrix')
            for c in arr(n.get('children',[])):
                ref(c,len(N));require(c not in parent and c!=i,'Multiple parents or self child');parent[c]=i
            if 'mesh'in n:ref(n['mesh'],len(M))
            if 'skin'in n:require('mesh'in n,'Skin without mesh');ref(n['skin'],len(K))
            if 'extras'in n:extras(n['extras'],'node')
            for k,size in (('rotation',4),('scale',3),('translation',3),('matrix',16)):
                if k in n:require(len(arr(n[k]))==size and np.isfinite(np.asarray(n[k],dtype=float)).all(),'Invalid transform')
            require('matrix' not in n or not set(n)&{'rotation','translation','scale'},'Conflicting node transform')
        for i in range(len(N)):
            found=set()
            while i in parent:
                require(i not in found,'Node cycle');found.add(i);i=parent[i]
        S=arr(d['scenes']);ref(d['scene'],len(S))
        for s in S:
            keys(s,'name nodes',('nodes',))
            for i in arr(s['nodes']):ref(i,len(N));require(i not in parent,'Scene node is not a root')
        for m in M:
            keys(m,'name extras primitives weights',('primitives',))
            if 'extras'in m:extras(m['extras'],'mesh')
            require(bool(arr(m['primitives'])),'Empty mesh')
            for p in m['primitives']:
                keys(p,'attributes indices material mode targets extras',('attributes','indices'))
                require(p.get('mode',4)==4,'Triangle lists only')
                if 'material'in p:ref(p['material'],len(materials))
                if 'extras'in p:extras(p['extras'],'primitive')
                at=p['attributes'];require(isinstance(at,dict) and 'POSITION'in at,'Missing POSITION')
                require(all(re.fullmatch(r'(POSITION|NORMAL|TANGENT|TEXCOORD_[01]|COLOR_0|JOINTS_0|WEIGHTS_0|__[A-Z0-9_]+)',k) for k in at),'Unsupported attribute semantic')
                pc=A[ref(at['POSITION'],len(A))]
                require(pc['type']=='VEC3' and pc['componentType']==5126,'Invalid POSITION')
                count=pc['count']
                for key,a in at.items():
                    q=A[ref(a,len(A))]
                    require(q['count']==count,'Unaligned vertex attribute')
                    typ=q['type']
                    if key=='NORMAL':require(typ=='VEC3' and q['componentType']==5126,'Invalid normal layout')
                    elif key=='TANGENT':require(typ=='VEC4' and q['componentType']==5126,'Invalid tangent layout')
                    elif key.startswith('TEXCOORD_'):require(typ=='VEC2','Invalid texture coordinates')
                    elif key=='COLOR_0':require(typ in ('VEC3','VEC4'),'Invalid color layout')
                idx=ref(p['indices'],len(A));ia=A[idx]
                require(ia['type']=='SCALAR' and ia['componentType'] in (5121,5123,5125) and not ia.get('normalized',False) and ia['count']%3==0 and int(self.array(idx).max())<count,'Invalid triangle index')
                for t in arr(p.get('targets',[])):
                    keys(t,'POSITION NORMAL TANGENT')
                    for a in t.values():
                        q=A[ref(a,len(A))];require(q['count']==count and q['type']=='VEC3' and q['componentType']==5126,'Invalid morph target')
        for a in arr(d.get('animations',[])):
            keys(a,'name samplers channels',('samplers','channels'))
            for s in arr(a['samplers']):
                keys(s,'input output interpolation',('input','output'))
                i=ref(s['input'],len(A));ref(s['output'],len(A))
                require(A[i]['type']=='SCALAR' and A[i]['componentType']==5126 and np.all(np.diff(self.array(i)[:,0])>0),'Invalid animation times')
                require(s.get('interpolation','LINEAR') in ('LINEAR','STEP','CUBICSPLINE'),'Unknown interpolation')
            for c in arr(a['channels']):
                keys(c,'sampler target',('sampler','target'));ref(c['sampler'],len(a['samplers']))
                t=c['target'];keys(t,'node path',('node','path'));ref(t['node'],len(N))
                require(t['path'] in ('translation','rotation','scale','weights'),'Unsupported animation path')
                sampler=a['samplers'][c['sampler']]
                inp=A[sampler['input']];out=A[sampler['output']]
                multiplier=3 if sampler.get('interpolation','LINEAR')=='CUBICSPLINE' else 1
                if t['path']=='weights':
                    node=N[t['node']]
                    require('mesh'in node,'Morph animation without mesh')
                    arity={len(p.get('targets',[])) for p in M[node['mesh']]['primitives']}
                    require(len(arity)==1 and min(arity)>0,'Inconsistent animated morph target count')
                    typ='SCALAR';multiplier*=min(arity)
                else:typ='VEC4' if t['path']=='rotation' else 'VEC3'
                require(out['componentType']==5126 and out['type']==typ and out['count']==inp['count']*multiplier,
                        'Inconsistent animation output layout')
        for s in K:
            keys(s,'joints inverseBindMatrices skeleton',('joints','inverseBindMatrices','skeleton'))
            bones=arr(s['joints']);require(len(bones)>0 and len(bones)==len(set(bones)),'Empty or duplicate bone domain')
            for j in bones:ref(j,len(N))
            root=ref(s['skeleton'],len(N))
            for j in bones:
                x=j
                while x!=root and x in parent:x=parent[x]
                require(x==root,'Skeleton is not an ancestor of every joint')
            ib=ref(s['inverseBindMatrices'],len(A));a=A[ib]
            require(a['componentType']==5126 and a['type']=='MAT4' and a['count']==len(bones) and not a.get('normalized',False),'Invalid inverse bind descriptor')
            mats=self.array(ib).reshape(-1,4,4)
            require(np.max(abs(mats[:,:,3]-[0,0,0,1]))<=1e-6 and np.all(abs(np.linalg.det(mats[:,:3,:3]))>1e-12),'Nonaffine or singular inverse bind')
        for n in N:
            if 'mesh' not in n:continue
            for p in M[n['mesh']]['primitives']:
                at=p['attributes'];has='JOINTS_0'in at or 'WEIGHTS_0'in at
                require(has==('skin'in n) and (not has or {'JOINTS_0','WEIGHTS_0'}<=set(at)),'Missing or unexpected skin influence')
                if not has:continue
                J=self.array(at['JOINTS_0']);W=self.array(at['WEIGHTS_0'])
                require(A[at['JOINTS_0']]['componentType'] in (5121,5123) and not A[at['JOINTS_0']].get('normalized',False) and
                        A[at['WEIGHTS_0']]['componentType']==5126 and not A[at['WEIGHTS_0']].get('normalized',False) and
                        J.shape==W.shape and J.shape[1]==4 and np.all(J<len(K[n['skin']]['joints'])) and
                        np.all(W>=0) and np.all(abs(W.sum(1)-1)<=1e-5),'Invalid native four-slot joint/weight rows')


def refs(d):
    for m in d['meshes']:
        for p in m['primitives']:
            yield p,'indices'
            for k in p['attributes']:yield p['attributes'],k
            for t in p.get('targets',[]):
                for k in t:yield t,k
    for x in d.get('animations',[]):
        for s in x['samplers']:
            for k in ('input','output'):yield s,k
    for s in d['skins']:yield s,'inverseBindMatrices'


def grouping(g):
    d=g.doc;skins=d['skins'];old=skins[0];bones=old['joints'];ibm=g.array(old['inverseBindMatrices'])
    for s in skins:
        require(s['joints']==bones and s['skeleton']==old['skeleton'] and
                g.array(s['inverseBindMatrices']).tobytes()==ibm.tobytes(),'Different ordered skin/bind domains')
    uses=Counter(n['mesh'] for n in d['nodes'] if 'mesh'in n)
    groups=[];nodes=[];oldJ=set()
    for i,n in enumerate(d['nodes']):
        if 'skin'not in n:continue
        require(uses[n['mesh']]==1,'Skinned mesh is shared, including unskinned references')
        pp=d['meshes'][n['mesh']]['primitives'];require(len(pp)==1,'One primitive per skinned mesh')
        a=pp[0]['attributes'];oldJ.add(a['JOINTS_0'])
        J=g.array(a['JOINTS_0']);W=g.array(a['WEIGHTS_0'])
        used=set(np.asarray(bones)[J[W>0]].tolist())
        require(0<len(used)<=MAX_PALETTE,'Primitive exceeds positive palette capacity')
        fit=[(len(b|used)-len(b),j)for j,b in enumerate(groups)if len(b|used)<=MAX_PALETTE]
        if fit: _,k=min(fit);groups[k]|=used
        else: k=len(groups);groups.append(set(used))
        nodes.append({'node':i,'mesh':n['mesh'],'oldSkin':n['skin'],'group':k})
    require(0<len(groups)<=MAX_SKINS,'Empty or over-cap palette groups')
    palettes=[[b for b in bones if b in s]for s in groups]
    # Output must also be representable in each original JOINTS_0 dtype.
    for z in nodes:
        at=d['meshes'][z['mesh']]['primitives'][0]['attributes']
        require(len(palettes[z['group']])-1<=np.iinfo(g.array(at['JOINTS_0']).dtype).max,'Palette index overflow')
    return {'actualProspectiveGroups':palettes,'actualOriginalSkinnedNodes':nodes,
            'actualOriginalJointAccessors':sorted(oldJ),
            'actualOriginalBindAccessorsIDs':sorted({s['inverseBindMatrices'] for s in skins})}


def pack(d,buf):
    d['buffers'][0]['byteLength']=len(buf)
    j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
    j+=b' '*((-len(j))%4);buf+=b'\0'*((-len(buf))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(buf),0x004e4942)+buf


def compact_native_skin_palette(data):
    """Return new GLB bytes and aggregate receipt; original bytes are immutable.

    Exact original positive global joint/bind associations and all W retained;
    zero-weight joint slots become legal local index zero. The output is not
    a general validator/optimizer or a claim about full GPU memory.
    """
    g=NativeGLB(data);plan=grouping(g);d=deepcopy(g.doc)
    old=d['skins'];bone=old[0]['joints'];rawIB=g.array(old[0]['inverseBindMatrices']);lookup={j:i for i,j in enumerate(bone)}
    payload={i:g.view(i)for i in range(len(d['bufferViews']))}
    def append(a,x,templateView):
        x=np.ascontiguousarray(x);b=deepcopy(templateView);b.pop('byteOffset',None);b.pop('byteStride',None);b['byteLength']=x.nbytes
        bID=len(d['bufferViews']);d['bufferViews'].append(b);payload[bID]=x.tobytes()
        a=deepcopy(a);a.pop('byteOffset',None);a['bufferView']=bID;a['count']=len(x)
        if 'min'in a:a['min']=x.min(0).tolist()
        if 'max'in a:a['max']=x.max(0).tolist()
        i=len(d['accessors']);d['accessors'].append(a);return i
    newSkins=[]
    for pal in plan['actualProspectiveGroups']:
        at=old[0]['inverseBindMatrices'];a=d['accessors'][at];ibm=rawIB[[lookup[x]for x in pal]]
        j=append(a,ibm,d['bufferViews'][a['bufferView']])
        newSkins.append({'joints':pal,'skeleton':old[0]['skeleton'],'inverseBindMatrices':j})
    slots=0
    for z in plan['actualOriginalSkinnedNodes']:
        n=d['nodes'][z['node']];a=d['meshes'][n['mesh']]['primitives'][0]['attributes']
        j0=a['JOINTS_0'];J=g.array(j0);W=g.array(a['WEIGHTS_0']);globalIDs=np.array(old[n['skin']]['joints'])[J]
        pal=newSkins[z['group']]['joints'];idx={v:i for i,v in enumerate(pal)}
        mapped=np.zeros_like(J);active=W>0;slots+=int(active.sum())
        mapped[active]=np.array([idx[x]for x in globalIDs[active]],dtype=J.dtype)
        require(np.array_equal(np.array(pal)[mapped][active],globalIDs[active]),'Internal global joint mismatch')
        jdesc=d['accessors'][j0];new=append(jdesc,mapped,d['bufferViews'][jdesc['bufferView']])
        a['JOINTS_0']=new;n['skin']=z['group']
    d['skins']=newSkins
    used={o[k]for o,k in refs(d)}
    drop=(set(plan['actualOriginalJointAccessors'])|set(plan['actualOriginalBindAccessorsIDs']))-used
    acc=d['accessors'];keep=[i for i in range(len(acc))if i not in drop];amap={j:i for i,j in enumerate(keep)}
    for o,k in refs(d):o[k]=amap[o[k]]
    d['accessors']=[acc[i]for i in keep]
    droppedViewCandidates={acc[i]['bufferView']for i in drop}
    retainedRefs={a['bufferView']for a in d['accessors']}|{x['bufferView']for x in d.get('images',[])}
    dropViews=droppedViewCandidates-retainedRefs;bv=d['bufferViews'];keepViews=[v for v in range(len(bv))if v not in dropViews];vmap={v:i for i,v in enumerate(keepViews)}
    for a in d['accessors']:a['bufferView']=vmap[a['bufferView']]
    for x in d.get('images',[]):x['bufferView']=vmap[x['bufferView']]
    buf=bytearray();d['bufferViews']=[]
    for v in keepViews:
        buf.extend(b'\0'*((-len(buf))%4));b=deepcopy(bv[v]);b['byteOffset']=len(buf);buf.extend(payload[v]);d['bufferViews'].append(b)
    out=pack(d,bytes(buf))
    q=NativeGLB(out)
    require(all(q.view(vmap[i])==payload[i] for i in keepViews),'Retained payload mismatch')
    return out,{'sourceSHA256':hashlib.sha256(data).hexdigest(),'candidateSHA256':hashlib.sha256(out).hexdigest(),
                'sourceBytes':len(data),'candidateBytes':len(out),'sourceSkinCount':len(old),
                'paletteSizes':[len(s['joints']) for s in newSkins],'positiveSlots':slots,
                'droppedAccessors':len(drop),'droppedViews':len(dropViews)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    data=a.source.read_bytes();out,receipt=compact_native_skin_palette(data)
    # Exclusive create, never overwrite a source/candidate.
    with a.output.open('xb') as f:f.write(out)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
