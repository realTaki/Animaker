"""Q9/e99 native source chart and direct orthographic ray intersections, millimetres."""
import numpy as np
import hashlib,json
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def emit(p,o):
    Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def read_source():
    q=Path('input/native-geometry.npz')
    lin=json.loads(Path('input/input-lineage.json').read_text())
    assert sha(q)==lin['transferred_npz_sha256']
    with np.load(q,allow_pickle=False) as z:
        for k,r in lin['exact_original_arrays'].items():
            a=z[k]
            assert list(a.shape)==r['shape'] and str(a.dtype)==r['dtype'] and hashlib.sha256(a.tobytes()).hexdigest()==r['sha256']
        j=np.where(z['joints']=='LowerLeg_L')[0]
        assert len(j)==1
        C=z['bind'][j[0],:3,3].copy()
        P=1000*(z['P']-C); F=z['F'].copy()
    return C,P,F

def normal(T):
    n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])
    a=np.linalg.norm(n,axis=1)
    return n/np.maximum(a[:,None],1e-300),a/2

def ray_first(T,xy):
    """Exact 2D barycentric highest-z first hit for orthographic +Z ray.
    All input triangles in one camera chart, short source-specific request.
    No front-face filtering: source nearest surface includes all faces.
    Return owner, hit depth, barycentric triple; no extrapolation.
    """
    e=T[:,1,:2]-T[:,0,:2];f=T[:,2,:2]-T[:,0,:2]
    det=e[:,0]*f[:,1]-e[:,1]*f[:,0]; ok=np.abs(det)>1e-12
    d=np.asarray(xy)[None,:]-T[:,0,:2]; a=np.zeros(len(T));b=a.copy()
    a[ok]=(d[ok,0]*f[ok,1]-d[ok,1]*f[ok,0])/det[ok]
    b[ok]=(e[ok,0]*d[ok,1]-e[ok,1]*d[ok,0])/det[ok]
    w=np.c_[1-a-b,a,b]; ids=np.flatnonzero(ok&(w.min(1)>=-1e-10))
    if not len(ids):return -1,None,None
    dep=(w[ids]*T[ids,:,2]).sum(1)
    i=ids[np.argmax(dep)]
    return int(i),float(np.max(dep)),w[i].tolist()

def design(xy,arm):
    u,v=np.asarray(xy).T/np.array([[15],[35]])
    return np.c_[np.ones(len(u)),v,v*v,v**3,(v**4 if arm=='A' else u*v*v),u,u*u,u*v,u*u*v]

def topology(F,nv):
    from collections import defaultdict
    edges=defaultdict(list)
    for i,(a,b,c) in enumerate(F):
        for u,v in ((a,b),(b,c),(c,a)):
            edges[tuple(sorted((int(u),int(v))))].append((i,int(u),int(v)))
    seen={0}; queue=[0]; adj=defaultdict(set); bd=defaultdict(set)
    for (u,v),row in edges.items():
        if len(row)==2:
            a,b=[r[0] for r in row];adj[a].add(b);adj[b].add(a)
        elif len(row)==1:bd[u].add(v);bd[v].add(u)
    while queue:
        q=queue.pop()
        nxt=adj[q]-seen;seen|=nxt;queue.extend(nxt)
    left=set(bd);loops=0
    while left:
        loops+=1;queue=[left.pop()]
        while queue:
            q=queue.pop()
            nxt=bd[q]&left;left-=nxt;queue.extend(nxt)
    return {'vertices':nv,'triangles':len(F),'edges':len(edges),'boundary_edges':sum(len(r)==1 for r in edges.values()),'Euler':nv-len(edges)+len(F),'face_connected':len(seen)==len(F),'boundary_loops':loops,'boundary_degree2':all(len(a)==2 for a in bd.values()),'nonmanifold_edges':sum(len(r)>2 for r in edges.values()),'same_directed_edges':sum(len(r)==2 and r[0][1:]==r[1][1:] for r in edges.values())}

def intersection_area(a,b):
    """Sutherland-Hodgman CCW triangle clipping; native graph XY overlap."""
    poly=[q.copy() for q in a]
    def cr(x,y):return float(x[0]*y[1]-x[1]*y[0])
    for x,y in zip(b,np.roll(b,-1,axis=0)):
        if not poly:return 0.0
        p=poly[-1];res=[];sp=cr(y-x,p-x)
        for q in poly:
            sq=cr(y-x,q-x)
            if (sp>=-1e-10)!=(sq>=-1e-10):
                if abs(sp-sq)>1e-18:res.append(p+(q-p)*(sp/(sp-sq)))
            if sq>=-1e-10:res.append(q)
            p=q;sp=sq
        poly=res
    return abs(sum(cr(x,y) for x,y in zip(poly,poly[1:]+poly[:1])))/2 if len(poly)>=3 else 0.0

def overlap(T2):
    a=[];mx=0.
    for i,x in enumerate(T2):
        for j,y in enumerate(T2[:i]):
            if np.any(x.max(0)<y.min(0)-1e-10) or np.any(y.max(0)<x.min(0)-1e-10):continue
            s=intersection_area(x,y);mx=max(mx,s)
            if s>1e-7:a.append((int(j),int(i),s))
    return {'pair_count':len(a),'max_overlap_mm2':mx,'positive_overlap_pairs':a}
