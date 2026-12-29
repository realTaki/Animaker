import sys,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB
from base.qa.strict_crossing_gate import exact
from collections import Counter,defaultdict
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb')); V=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_ROUND2_WORK}/candidate-v5.glb'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def topology(p,f,weld=True):
    if weld:
        q,i=np.unique(np.asarray(p,dtype=np.float32),axis=0,return_inverse=True);g=i[f]
    else:q=np.asarray(p);g=f
    q=q.astype(float); E=np.sort(np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]),axis=1)
    e,n=np.unique(E,axis=0,return_counts=True);D=np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]])
    dd=Counter(map(tuple,D.tolist()))
    boundary=e[n==1];incidence=defaultdict(list)
    for u,v in boundary:incidence[int(u)].append(int(v));incidence[int(v)].append(int(u))
    B=set(incidence);groups=[]
    while B:
        k=B.pop();stack=[k];grp=[k]
        while stack:
            for x in incidence[stack.pop()]:
                if x in B:B.remove(x);stack.append(x);grp.append(x)
        xyz=q[grp];groups.append({'vertices':len(grp),'degree_hist':dict(Counter(len(incidence[v]) for v in grp)),'center_m':xyz.mean(0).tolist(),'bounds_m':[xyz.min(0).tolist(),xyz.max(0).tolist()],'vertex_ids':grp})
    G=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(q),len(q))).tocsr(); count,ids=connected_components(G,directed=False)
    size=Counter(ids.tolist()); comp_t=Counter(ids[g[:,0]].tolist())
    ar=np.linalg.norm(np.cross(q[g[:,1]]-q[g[:,0]],q[g[:,2]]-q[g[:,0]]),axis=1)
    bad=int(np.sum(ar<=1e-12))
    directed_bad=sum(1 for (u,v),nn in zip(e,n) if nn==2 and (dd[int(u),int(v)]!=1 or dd[int(v),int(u)]!=1))
    return {'raw_vertices':len(p),'physical_vertices':len(q),'triangles':len(g),'edges':len(e),'euler':len(q)-len(e)+len(g),'components':count,'largest_components':sorted([{'vertices':s,'triangles':comp_t[k]}for k,s in size.items()],key=lambda x:-x['triangles'])[:10],'boundary_edge_count':len(boundary),'boundary_components':groups,'nonmanifold_edges':int((n>2).sum()),'bad_directed_interior_edges':directed_bad,'degenerate_triangles_area2_le1e12':bad},q,g
def morph_names(m,n):return m.morph_names(n)
def get(path,typ):
    a=PosedGLB(path);parts={p.name:p for p in a.parts()}; surf={name:(n,k,p)for n,k,name,p in a.surfaces()}
    keys=[k for k in parts if (k.startswith('new-head.') if typ=='V5' else k.split('/')[0] in ('head','eye.L','eye.R','mouth'))]
    out={}
    for k in keys:
        p=parts[k];n,j,prim=surf[k];rawP=a.array(prim['attributes']['POSITION']);F=a.triangles(k,prim);assert np.array_equal(F,p.triangles)
        res,q,g=topology(p.points,p.triangles)
        res['strict_self_pairs']=len(exact(np.asarray(p.points,dtype=np.float32).astype(float),F,np.ones(len(F),bool)))
        res['raw_attr_sha']={key:arrsha(a.array(i)) for key,i in prim['attributes'].items()}
        res['raw_index_sha']=arrsha(a.array(prim['indices'])) if 'indices'in prim else arrsha(F)
        res['actual_world_bounds_m']=[p.points.min(0).tolist(),p.points.max(0).tolist()]
        res['native_morph_names']=morph_names(a,n)
        res['material_index']=prim.get('material')
        res['skin_index']=a.nodes[n].get('skin')
        jnt=a.array(prim['attributes']['JOINTS_0']) if 'JOINTS_0' in prim['attributes'] else None
        res['skin_joint_index_unique']=sorted(set(jnt.ravel().tolist())) if jnt is not None else []
        # Avoid raw boundary coordinates/IDs in aggregate; private arrays retained only in function.
        for b in res['boundary_components']:b.pop('vertex_ids')
        out[k]=res
    skin=a.doc.get('skins',[]);skins=[]
    for s in skin:
        skins.append({'joint_names':[a.nodes[x]['name']for x in s['joints']],'inverse_bind_sha':arrsha(a.array(s['inverseBindMatrices'])) if 'inverseBindMatrices'in s else None})
    clips=[]
    for x in a.doc.get('animations',[]):
        clips.append({'name':x.get('name'),'channel_count':len(x['channels']),'weight_channels':[a.nodes[c['target']['node']].get('name') for c in x['channels'] if c['target']['path']=='weights']})
    return {'sha256':sha(path),'head_names':keys,'parts':out,'skins':skins,'clips':clips},a,parts,surf
r0,A,AP,AS=get(P,'prior');r1,B,BP,BS=get(V,'V5')
common=[]
for k in AP.keys()&BP.keys():
    pa,pb=AP[k],BP[k]
    if k.startswith(('hair.','new-hair.')):continue
    na,ja,sa=AS[k];nb,jb,sb=BS[k]
    common.append({'part':k,'worldP_exact':np.array_equal(pa.points,pb.points),'F_exact':np.array_equal(pa.triangles,pb.triangles),
     'attrs_equal_names':sorted(key for key in sa['attributes'].keys()&sb['attributes'].keys() if np.array_equal(A.array(sa['attributes'][key]),B.array(sb['attributes'][key]))),'attr_keys_a':sorted(sa['attributes']),'attr_keys_b':sorted(sb['attributes'])})
out={'scope':'Independent read-only actual GLB physical exact Float32 world weld, native raw attribute/accessor hashes, morph/rig and selected per-part strict self, not source truth or full between-mesh contacts. Boundary components are geometric—not automatically semantically valid eye/mouth holes.','prior':r0,'V5':r1,'common_body_parts':common}
(Path(__file__).parent/'preflight.json').write_text(json.dumps(out,indent=2)+'\n')
for model in ('prior','V5'):
 print('\n',model,out[model]['sha256'])
 for k,v in out[model]['parts'].items():
  print(k,v['physical_vertices'],v['triangles'],'Euler',v['euler'],'comps',v['components'],'boundary',[b['vertices']for b in v['boundary_components']],'nonman',v['nonmanifold_edges'],'deg',v['degenerate_triangles_area2_le1e12'],'strict',v['strict_self_pairs'],'morph',v['native_morph_names'])
 print('clips',[(x['name'],len(x['weight_channels'])) for x in out[model]['clips']])
print('common body',len(common),'exact P/I',sum(x['worldP_exact']and x['F_exact']for x in common))
