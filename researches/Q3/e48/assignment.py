"""Known actual measured native hair guide and rig; no weights or semantic strand inference."""
import numpy as np
def hierarchy(m,selected_mats):
    groups=m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups']
    roots=sorted(j for g in groups if g.get('comment')=='Hair' for j in g['bones'])
    assert len(roots)==len(set(roots)) and len(roots)>=2
    index={j:i for i,j in enumerate(roots)}
    def root_of(j):
        while j not in index:
            if j not in m.parent:return -1
            j=m.parent[j]
        return index[j]
    assert all(root_of(m.parent[r])==-1 for r in roots if r in m.parent)
    joints=set(j for n,_,_,p in m.surfaces() if p.get('material') in selected_mats for j in m.doc['skins'][m.nodes[n]['skin']]['joints'])
    assert all(r in joints for r in roots)
    # Include authored finite child joint links, not extension colliders, unrelated
    # non-skin nodes, inferred endpoint extrapolation, parent-to-root line, or weights.
    w=m.world();edges=[]
    for i,r in enumerate(roots):
        ed=np.array([(w[m.parent[j]][:3,3],w[j][:3,3])for j in sorted(joints)if j in m.parent and m.parent[j] in joints and root_of(j)==i and root_of(m.parent[j])==i and np.linalg.norm(w[j][:3,3]-w[m.parent[j]][:3,3])>1e-5])
        assert ed.ndim==3 and len(ed)>=1
        edges.append(ed)
    return roots,np.array([w[j][:3,3]for j in roots]),edges,root_of
def sample_guide(row):
    p=row['pts'].mean(axis=1)
    return np.column_stack([np.interp(np.linspace(0,1,101),row['t'],p[:,i])for i in range(3)])
def segment_dist(P,edges):
    a,b=edges[:,0],edges[:,1];v=b-a;d=P[:,None]-a[None]
    s=np.clip(np.einsum('nki,ki->nk',d,v)/np.sum(v*v,axis=1),0,1)
    return np.sqrt(np.min(np.sum((d-s[...,None]*v)**2,axis=2),axis=1))
def scores(P,roots,edge,mode):
    if mode=='A':
        distance=np.linalg.norm(P[:,None]-roots[None],axis=2)
    elif mode=='B':
        distance=np.column_stack([segment_dist(P,ed)for ed in edge])
    else:raise ValueError(mode)
    return np.sqrt(np.mean(distance**2,axis=0))*1000
def outcome(s):
    order=np.argsort(s,kind='stable')
    return {'label':int(order[0]),'margin_mm':float(s[order[1]]-s[order[0]]),'decisive':bool(s[order[1]]-s[order[0]]>=1.)}
