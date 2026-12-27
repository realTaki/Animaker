"""Check actual glTF triangle crossings, not just edge incidence. Requires NumPy/SciPy.
Ignores shared-index neighbours, exact tangencies and coplanar overlaps. A zero is
therefore a necessary gate for the tested domain, not proof of an intersection-free mesh.
Reads ordinary single-buffer triangle GLBs, one primitive at a time in mesh-local rest space.
Coordinates are the POSITION accessor's original units (standard glTF: metres). Intersection
parameters are dimensionless. No animation/skin pose, shader displacement, cross-primitive,
near-contact clearance, global self-intersection or coplanar-contact guarantee is implied.
"""
import argparse,json,struct,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from fnmatch import fnmatch

def candidates(points,triangles,chosen):
    tri=points[triangles];cen=tri.mean(1);rad=np.linalg.norm(tri-cen[:,None],axis=2).max(1);tree=cKDTree(cen)
    lo=tri.min(1);hi=tri.max(1);keys=set();rmax=float(rad.max())
    for ix in np.flatnonzero(chosen):
        nb=np.asarray(tree.query_ball_point(cen[ix],float(rad[ix]+rmax+1e-12)),dtype=int)
        if not nb.size:continue
        keep=(nb!=ix)&(np.linalg.norm(cen[nb]-cen[ix],axis=1)<=rad[ix]+rad[nb]+1e-12)
        # Closed AABBs can meet at metric boundary in one axis (thin triangles).
        keep&=((hi[nb]>=lo[ix])&(lo[nb]<=hi[ix])).all(1);nb=nb[keep]
        if not nb.size:continue
        touch=(triangles[nb,:,None]==triangles[ix][None,None,:]).any(axis=(1,2))
        for j in nb[~touch]:keys.add((min(ix,int(j)),max(ix,int(j))))
    return np.asarray(sorted(keys),dtype=int).reshape(-1,2)
def penetrating(A,B,eps=1e-5):
    e1=B[:,1]-B[:,0];e2=B[:,2]-B[:,0];ret=np.zeros(len(A),bool)
    for k in range(3):
        o=A[:,k];ray=A[:,(k+1)%3]-o;h=np.cross(ray,e2);det=np.einsum('ij,ij->i',e1,h)
        # Scale the determinant test to local edge lengths; no global unit threshold.
        scale=np.linalg.norm(e1,axis=1)*np.linalg.norm(ray,axis=1)*np.linalg.norm(e2,axis=1)
        ok=(scale>0)&(np.abs(det)>scale*1e-9);f=np.divide(1.,det,out=np.zeros_like(det),where=ok)
        s=o-B[:,0];u=f*np.einsum('ij,ij->i',s,h);q=np.cross(s,e1)
        v=f*np.einsum('ij,ij->i',ray,q);t=f*np.einsum('ij,ij->i',e2,q)
        ret|=ok&(u>eps)&(v>eps)&(u+v<1-eps)&(t>eps)&(t<1-eps)
    return ret
def exact(points,faces,chosen):
    pairs=candidates(points,faces,chosen);t=points[faces]
    crossed=penetrating(t[pairs[:,0]],t[pairs[:,1]])|penetrating(t[pairs[:,1]],t[pairs[:,0]])
    return pairs[crossed]
def cross_exact(points_a,faces_a,points_b,faces_b,*,selected_a=None,selected_b=None):
    """Strict intersections between two *already posed* primitives in the same coordinates.

    Each mask limits its own primitive; both defaults select the whole primitive.
    Return pairs of original (face_a, face_b) zero-based indices, never internal
    contacts of either primitive. An empty selection is an untested domain and
    raises. Caller must apply actual transforms/skin/weights before invoking.
    Same geometric contact limitations as exact(); no swept collision guarantee.
    """
    def validate(points,faces,selected):
        p=np.asarray(points,dtype=float);f=np.asarray(faces)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
            raise ValueError('Expected finite Nx3 posed positions in one shared coordinate frame')
        if f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not len(f) or f.min()<0 or f.max()>=len(p):
            raise ValueError('Expected an integer, in-range, nonempty triangle index array')
        if selected is None:chosen=np.arange(len(f))
        else:
            s=np.asarray(selected)
            if s.dtype.kind!='b' or s.shape!=(len(f),):raise ValueError('Selection must be a boolean mask for this primitive')
            chosen=np.flatnonzero(s)
        if not len(chosen):raise ValueError('Empty selected region is not a passed collision gate')
        return p,f.astype(np.intp,copy=False),chosen
    a,fa,ia=validate(points_a,faces_a,selected_a)
    b,fb,ib=validate(points_b,faces_b,selected_b)
    # Offset B indices so only genuine shared indices within a single primitive
    # are disregarded by the existing gate. The result is then restricted to
    # A/B pairs and mapped back to their original IDs, including after ROI cuts.
    cut=len(ia);faces=np.vstack((fa[ia],fb[ib]+len(a)))
    pairs=exact(np.vstack((a,b)),faces,np.arange(len(faces))<cut)
    cross=pairs[(pairs[:,0]<cut)&(pairs[:,1]>=cut)]
    return np.column_stack((ia[cross[:,0]],ib[cross[:,1]-cut])).astype(np.intp,copy=False)

def fixture():
    v=np.array([[-1,-1,0],[1,-1,0],[0,1,0],[-.2,-.2,-1],[.1,0,1],[.5,-.1,-1],
                [0,2,0],[.78,.78,-1],[.88,.78,1],[.78,.88,1]],float);f=np.array([[0,1,2],[3,4,5],[1,2,6],[7,8,9]],int)
    for u in (.001,1,1000):
        assert [0,3] in candidates(v*u,f,np.ones(len(f),bool)).tolist()
        assert exact(v*u,f,np.ones(len(f),bool)).tolist()==[[0,1]]
        assert exact(v*u,f,np.array([0,0,1,1],bool)).size==0
    print("fixture passed: true internal crossing; shared edge; AABB-only false positive; scale x 0.001/1/1000")
def mesh(file,node,primitive,morphs=None):
    raw=file.read_bytes();magic,version,length=struct.unpack_from('<4sII',raw)
    if (magic,version,length)!=(b'glTF',2,len(raw)):raise ValueError('Expected a GLB v2')
    length,kind=struct.unpack_from('<II',raw,12);j=json.loads(raw[20:20+length]);offset=20+length;bl,bt=struct.unpack_from('<II',raw,offset);buf=raw[offset+8:offset+8+bl]
    if kind!=0x4e4f534a or bt!=0x004e4942 or len(buf)!=bl:raise ValueError('Missing ordinary JSON/BIN GLB chunks')
    nodes=[x for x in j['nodes'] if x.get('name')==node and 'mesh' in x]
    if len(nodes)!=1:raise ValueError('Specify an unambiguous mesh node')
    mj=j['meshes'][nodes[0]['mesh']];prim=mj['primitives'][primitive]
    if prim.get('mode',4)!=4 or 'extensions' in prim:raise ValueError('Only uncompressed triangles')
    def read(i):
        a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
        if 'sparse' in a or v.get('buffer',0)!=0:raise ValueError('Unsupported sparse or external buffers')
        typ=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);n={'SCALAR':1,'VEC3':3}[a['type']]
        return np.ndarray((a['count'],n),typ,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*typ.itemsize),typ.itemsize)).copy()
    pos=read(prim['attributes']['POSITION']).astype(float);ix=(read(prim['indices']) if 'indices' in prim else np.arange(len(pos))).reshape(-1,3)
    if morphs:
        names=mj.get('extras',{}).get('targetNames',[])
        for name,weight in morphs.items():
            if names.count(name)!=1:raise ValueError(f'Missing/ambiguous morph label {name!r}; available labels: {names}')
            if not np.isfinite(weight):raise ValueError('Morph weight must be finite')
            target=prim.get('targets',[])[names.index(name)]
            if 'POSITION' not in target:raise ValueError(f'{name!r} has no POSITION deltas on this primitive')
            d=read(target['POSITION']); 
            if pos.shape!=d.shape:raise ValueError('Morph delta size does not match its base')
            pos+=float(weight)*d
    if len(ix)==0 or not np.isfinite(pos).all() or ix.max()>=len(pos):raise ValueError('Invalid triangulated geometry')
    return hashlib.sha256(raw).hexdigest(),pos,ix,prim.get('extras',{}).get('realMeshEdgeLoops',{})
def acknowledged(spec,signature,node,primitive,crossings,morphs=None):
    """Only previously reviewed pairs on exactly this primitive/asset can be exempt.
    Stale entries are rejected, not ignored. The raw total is always retained."""
    if (spec.get('assetSha256'),spec.get('node'),spec.get('primitive'))!=(signature,node,primitive):
        raise ValueError('Allowlist is not pinned to this exact asset SHA, node and primitive.')
    if spec.get('morphWeights',{})!=(morphs or {}):raise ValueError('Allowlist is not pinned to these exact explicit morph weights')
    known={tuple(map(int,p)) for p in crossings};accepted={}
    for item in spec.get('pairs',[]):
        raw=item.get('triangles');why=item.get('reason')
        if not isinstance(raw,list) or len(raw)!=2 or any(type(i) is not int for i in raw) or not isinstance(why,str) or not why.strip():
            raise ValueError('Each allowlisted pair needs exactly two primitive triangle indices and a nonempty reason.')
        key=tuple(sorted(raw))
        if key in accepted or key not in known:raise ValueError(f'Duplicate or stale allowlist entry: {key}')
        accepted[key]=why.strip()
    return accepted
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('glb',type=Path,nargs='?');p.add_argument('--node');p.add_argument('--primitive',type=int,default=0)
    p.add_argument('--loop',action='append',help='Match exported realMeshEdgeLoops, testing any triangle touching them against all remaining faces');p.add_argument('--self-test',action='store_true');p.add_argument('--check',action='store_true',help='exit 1 on a strictly intersecting pair')
    p.add_argument('--morph',action='append',default=[],metavar='NAME=WEIGHT',help='Apply explicit ordinary named POSITION morphs; unspecified targets are 0; does not evaluate skeletal animation')
    p.add_argument('--allowlist',type=Path,help='JSON with assetSha256,node,primitive,pairs:[{triangles:[i,j],reason:...}]; retain total and reasons')
    a=p.parse_args()
    if a.self_test:fixture();return
    if not (a.glb and a.node):p.error('A GLB and --node are required')
    weights={}
    for term in a.morph:
        if '=' not in term:p.error('--morph needs NAME=finite_number')
        key,num=term.rsplit('=',1)
        try:n=float(num)
        except ValueError:p.error('--morph needs NAME=finite_number')
        if key in weights or not key or not np.isfinite(n):p.error('Each morph name must be present once and paired with a finite weight')
        weights[key]=n
    sha,x,f,regions=mesh(a.glb,a.node,a.primitive,weights);sel=np.ones(len(f),bool)
    names=[]
    if a.loop:
        names=[n for n in regions if any(fnmatch(n,pat) for pat in a.loop)]
        if not names:p.error('No corresponding region exported; refusing to test an empty mask.')
        points=np.unique([i for n in names for ring in regions[n] for i in ring]);sel=np.isin(f,points).any(1)
    bad=exact(x,f,sel);ok=acknowledged(json.loads(a.allowlist.read_text()),sha,a.node,a.primitive,bad,weights) if a.allowlist else {}
    unresolved=[list(map(int,k)) for k in bad if tuple(k) not in ok]
    print(json.dumps({'sha256':sha,'node':a.node,'primitive':a.primitive,'loopNames':names,'morphWeights':weights,'trianglesSelected':int(sel.sum()),'strictCrossingPairs':len(bad),'affectedTriangles':len(np.unique(bad)),'unresolvedCrossings':len(unresolved),'reviewedExceptions':[{'triangles':list(k),'reason':why} for k,why in ok.items()],'firstUnresolvedPairs':unresolved[:12],'scope':'Mesh-local rest coordinates (glTF standard: metres), dimensionless interior tests. Shared-index neighbours and coplanar/tangent contacts not counted. One primitive; explicitly requested POSITION morphs only (all unspecified weights zero); no skeletal pose, swept collision, shader geometry or minimum-gap proof.'},indent=1))
    if a.check and unresolved:sys.exit(1)
if __name__=='__main__':main()

