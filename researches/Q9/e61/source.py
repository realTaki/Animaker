"""Read-only exact authorized native single-mesh CC0 original source and its original physical lineage."""
import collections,hashlib,json,struct,sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
ROOT=Path('${ANIMAKE_SIROINO_ORIGINAL_BUDGET_STUDY}')
sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
H=lambda x:hashlib.sha256(x).hexdigest()
digest=lambda x:H(np.ascontiguousarray(x).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'config.json')
PINS={'PC':{'native':'00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029','lineage':'ca6a91e4466257cf8a20e65a37f6bdd0a6618a3ff28e360c7365c3926cde15c1','receipt':'99cc4e1111918b4249ef69892eec88835f9c5720e44d719764045718d27167be','original':'0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'},'Mobile':{'native':'ce64af4973f646e6acf4e0f6ec6d52d2977208df048ea4b6b07c84b5d5748a71','lineage':'33e4386ebbac23e001f4896364cd702e009982b5dbbd0cae63f1667998d2f6b1','receipt':'102ed4c6c68a88c8003628d2e971c3aa32501168a8c1734b447e476e375d7233','original':'c7e7cef3e9870da698e98126a747bacb2987f9c4ea02aa6b95b610c2c9642cf1'}}
SIZE={'PC':(9807,8421,16704),'Mobile':(2317,1790,3500)}
def paths(role):
    return {'native':ROOT/f'{role}-original-copy.glb','lineage':ROOT/f'{role}-original-copy-lineage.npz','receipt':ROOT/f'{role}-source-receipt.json','original':ROOT/f'{role}-source-private.npz'}
def unpack(p):
    b=Path(p).read_bytes();assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b))
    n,k=struct.unpack_from('<II',b,12);assert n%4==0 and k==0x4e4f534a
    d=json.loads(b[20:20+n]);m,k=struct.unpack_from('<II',b,20+n);assert m%4==0 and k==0x004e4942 and 28+n+m==len(b)
    return d,b[28+n:]
def inspect_layout(d,b,expected_type=5126):
    # Deliberately conservative source-specific single-buffer layout. All actual
    # extensions recognized, all view references recursively counted, no aliases.
    assert set(d)=={'asset','bufferViews','accessors','nodes','meshes','scenes','scene','skins','animations','materials','images','textures','extensionsUsed','buffers'}
    assert d['extensionsUsed']==['KHR_texture_transform'] and not d.get('extensionsRequired')
    def walk(x,key=''):
        if isinstance(x,dict):
            for k,v in x.items():
                if k=='extensions':assert set(v)=={'KHR_texture_transform'}and set(v['KHR_texture_transform'])<= {'offset','scale','rotation','texCoord'}
                yield from walk(v,k)
        elif isinstance(x,list):
            for v in x:yield from walk(v,key)
        elif key=='bufferView':assert type(x)==int;yield x
    refs=collections.Counter(walk(d));views=d['bufferViews'];assert set(refs)==set(range(len(views))) and set(refs.values())=={1}
    assert len(d['buffers'])==1 and set(d['buffers'][0])=={'byteLength'}
    n=d['buffers'][0]['byteLength'];assert n<=len(b)<=n+3 and not any(b[n:])
    blobs={};last=0
    for i,v in sorted(enumerate(views),key=lambda t:t[1]['byteOffset']):
        assert set(v)<= {'buffer','byteOffset','byteLength','target'} and v['buffer']==0
        off=v['byteOffset'];end=off+v['byteLength'];assert off%4==0 and off>=last and off-last<=3 and end<=n and end>off and not any(b[last:off])
        blobs[i]=b[off:end];last=end
    assert n-last<=3 and not any(b[last:n])
    assert len(d['meshes'])==1 and len(d['meshes'][0]['primitives'])==1 and len(d['skins'])==1
    prim=d['meshes'][0]['primitives'][0];at=prim['attributes'];assert prim.get('mode',4)==4 and at['WEIGHTS_0']==7 and at['JOINTS_0']==6
    assert sorted(k for k in at if k.startswith('WEIGHTS_')or k.startswith('JOINTS_'))==['JOINTS_0','WEIGHTS_0']
    # Verify selected W accessor has exactly one semantic reference and no
    # accessor-level alias (arrays/images and sparse refs already unique).
    acc_refs=collections.Counter(at.values());acc_refs[prim['indices']]+=1
    for t in prim.get('targets',[]):acc_refs.update(t.values())
    for skin in d['skins']:acc_refs[skin['inverseBindMatrices']]+=1
    for anim in d['animations']:
        for s in anim['samplers']:acc_refs.update([s['input'],s['output']])
    assert acc_refs[7]==1 and set(acc_refs)<=set(range(len(d['accessors'])))
    a=d['accessors'][7];assert set(a)==({'componentType','count','type','bufferView'}|({'normalized'}if expected_type!=5126 else set()))
    assert a['componentType']==expected_type and a['type']=='VEC4' and a['bufferView']==7
    assert a.get('normalized',False)==(expected_type!=5126)
    assert views[7].get('target')==34962
    typ={5126:'<f4',5121:'u1',5123:'<u2'}[expected_type];x=np.frombuffer(blobs[7],typ).reshape(a['count'],4);assert x.nbytes==views[7]['byteLength']
    return x,blobs,prim
def source(role):
    ps=paths(role)
    for k,h in PINS[role].items():assert S(ps[k])==h
    d,b=unpack(ps['native']);W,_,pr=inspect_layout(d,b)
    p=PosedGLB(ps['native']);surf=list(p.surfaces());assert len(surf)==1
    node,k,name,_=surf[0];assert k==0 and node==60 and name==f'{role}-original-copy/0'
    rest=p.parts()[0];z=np.load(ps['lineage']);ids=z['render_source_vertex'];U,first,inv=np.unique(ids,return_index=True,return_inverse=True)
    v,n,f=SIZE[role];F=np.asarray(z['physical_source_F'],int);fids=np.asarray(z['physical_source_face'],int)
    orig=np.load(ps['original']);assert len(W)==v and len(U)==n and len(F)==f and np.array_equal(U,np.arange(n)) and np.array_equal(ids,inv) and np.array_equal(rest.triangles,z['render_I']) and np.array_equal(inv[rest.triangles],F) and np.array_equal(F,orig['F']) and np.array_equal(fids,np.arange(f))
    j=p.array(pr['attributes']['JOINTS_0']);assert np.isfinite(W).all()and W.min()>=0 and W.max()<=1 and np.all(W.sum(1)>0)and j.min()>=0 and j.max()<len(d['skins'][0]['joints'])
    assert np.array_equal(W,W[first][inv]) and np.array_equal(j,j[first][inv]) and np.array_equal(rest.points,rest.points[first][inv])
    assert np.allclose(W.sum(1,dtype=float),1,rtol=0,atol=2e-7)
    assert len(p.morph_names(node))==98 and all(len(x['targets'])==98 for x in [pr]) and len(d['skins'][0]['joints'])==60
    assert len(d['animations'])==4 and all(p.clip_length(c['clip'])==2 for c in cfg()['cases'] if c['clip'])
    return p,{'d':d,'W':W,'j':j,'pr':pr,'node':node,'first':first,'inv':inv,'F':F,'rawI':rest.triangles,'rest':rest.points,'faceIDs':fids}
def state(p,z,c):
    parts=p.parts(clip=c['clip'],time=c['time'],morphs=c['morphs']);assert len(parts)==1 and np.array_equal(parts[0].triangles,z['rawI'])
    raw=parts[0].points;P=raw[z['first']];dup=float(np.linalg.norm(raw-P[z['inv']],axis=1).max())
    assert np.isfinite(raw).all()
    return raw,P,dup
def posed_normal(p,z,c):
    # Direct independent LBS normal convention used by stock skinnormal_vertex:
    # weighted linear bone matrix times morphed source corner normal, normalized.
    d=p.doc;pr=z['pr'];n=p.array(pr['attributes']['NORMAL']).copy();names=p.morph_names(z['node'])
    for name,w in c['morphs'].items():n+=w*p.array(pr['targets'][names.index(name)]['NORMAL'])
    moved=p._at_time(c['clip'],c['time']) if c['clip'] else {};place=p.world(moved=moved)
    skin=d['skins'][0];mat=np.array([place[j] for j in skin['joints']]) @ p.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    w=p.array(pr['attributes']['WEIGHTS_0']);w=w/w.sum(1,keepdims=True);j=p.array(pr['attributes']['JOINTS_0']).astype(int)
    m=np.einsum('vj,vjab->vab',w,mat[j,:,:][:,:,:3,:3])
    v=np.einsum('vab,vb->va',m,n);length=np.linalg.norm(v,axis=1)
    assert np.isfinite(v).all()and np.min(length)>1e-10
    return v/length[:,None]
