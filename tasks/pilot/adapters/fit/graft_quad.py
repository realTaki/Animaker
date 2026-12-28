"""Replace a connected four-sided skin region by welded semantic feature rings.
IDs on every untouched face and the ordered boundary remain stable. Reuse
orphaned interior point slots; only real, adjacent quad edges are advertised.
"""
import copy
import numpy as np
from .quad_shell import validate
def graft(cage,removed_faces,boundary,rings,floor,key):
    q=copy.deepcopy(cage);removed=set(removed_faces);boundary=list(boundary)
    if len(boundary)%2 or len(set(boundary))!=len(boundary) or not rings:raise ValueError('simple even feature rim required')
    fs=q['faces'];tags=q.get('faceRegions',['skin']*len(fs));regions=[v for i,v in enumerate(tags) if i not in removed];outer=[a for i,a in enumerate(fs) if i not in removed]
    released=sorted(set(v for i in removed for v in fs[i])-set(v for f in outer for v in f))
    protected={i for group in q['loops'].values() for ring in group for i in ring}
    if protected & set(released):raise ValueError('Cannot release another named semantic feature')
    if len(released)>sum(map(len,rings))+1:raise ValueError('Not enough new feature points to reuse internal slots')
    def put(p):
        p=np.asarray(p,float);assert p.shape==(3,) and np.all(np.isfinite(p));p=p.round(8).tolist()
        if released:i=released.pop(0);q['vertices'][i]=p;return i
        i=len(q['vertices']);q['vertices'].append(p);return i
    path=[boundary];N=len(boundary)
    for layer,pts in enumerate(rings):
        if len(pts)!=N:raise ValueError('Expected a coherent set of correspondence rings')
        nxt=[put(p) for p in pts];r=path[-1]
        for j in range(N):k=(j+1)%N;outer.append([r[j],r[k],nxt[k],nxt[j]]);regions.append(key+':'+str(layer))
        path.append(nxt)
    center=put(floor);r=path[-1]
    for j in range(0,N,2):outer.append([center,r[j],r[(j+1)%N],r[(j+2)%N]]);regions.append(key+':floor')
    q['faces']=outer;q['faceRegions']=regions;q['loops'][key]=path;m=validate(q)
    if m['euler']!=2 or m['boundaryEdges'] or m['nonmanifoldEdges'] or m['misorientedSharedEdges']:raise ValueError(('Invalid edit',m))
    return q
