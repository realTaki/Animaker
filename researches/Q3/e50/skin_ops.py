"""Native source chart mapping, selected actual original W reads and exact original LBS diagnostic."""
import numpy as np
from scipy.spatial.transform import Rotation
from posed_glb import KIND
def raw_map(data):
    m=data['m'];surf={nm:(n,p)for n,_,nm,p in m.surfaces()};refs=[]
    for r in data['raw']:
        n,p=surf[r['prim']];assert n==r['node'];skin_index=m.nodes[n]['skin'];skin=m.doc['skins'][skin_index]
        for i in r['raw_ids']:refs.append((n,int(i),r['prim'],skin_index))
    assert len(refs)==len(data['P']);return refs,surf
def chart_geometry(data,r,refs,surf):
    physical=r['physical_index'];flat=physical.ravel();inv=data['physical_inverse'];idx=np.flatnonzero(np.isin(inv,flat));skins=sorted({refs[i][3]for i in idx});assert len(skins)==1
    si=skins[0];m=data['m'];skin=m.doc['skins'][si];joints=np.array(skin['joints'],int);assert len(joints)==len(set(joints))
    # same original source skin/IBM across entire chart; candidate cannot invent unavailable joints.
    ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    lookup={int(q):[]for q in flat}
    for i in idx:lookup[int(inv[i])].append(refs[i])
    donor_rows=[int(np.argmin(abs(r['t']-x)))for x in (0,.2,.4,.6,.8,1)]
    donor_ok=len(set(donor_rows))==6 and donor_rows[0]==0 and donor_rows[-1]==len(physical)-1
    gi={int(q):i for i,q in enumerate(flat)}
    f=data['F'][data['face_owners']==r['owner']];g=np.vectorize(gi.__getitem__)(inv[f]);assert len(f)==r['T']
    return {'physical':physical,'t':r['t'],'native_local_P':data['V'][physical],'neutral_common_P':data['world_unique'][physical],'chart_F':g,'skin_index':si,'joints':joints,'ibm':ib,'lookup':lookup,'donor_rows':np.array(donor_rows,int),'donor_unique':bool(donor_ok)}
def read_rows(model,i,ids):
    """Only selected native JOINTS/WEIGHTS rows; prevent full accessor reads."""
    assert i in model.forbidden
    a=model.doc['accessors'][i];v=model.doc['bufferViews'][a['bufferView']]
    assert a['type']=='VEC4' and 'sparse'not in a and v.get('buffer',0)==0
    typ=np.dtype(KIND[a['componentType']]);stride=v.get('byteStride',typ.itemsize*4);start=v.get('byteOffset',0)+a.get('byteOffset',0)
    out={}
    for z in sorted(set(map(int,ids))):
        assert 0<=z<a['count'];off=start+z*stride;assert off+4*typ.itemsize<=v.get('byteOffset',0)+v['byteLength']
        q=np.frombuffer(model.file.bin[off:off+4*typ.itemsize],dtype=typ,count=4).copy()
        if a.get('normalized'):q=np.maximum(q/float(np.iinfo(typ).max),-1)
        out[z]=q
    return out
def selected_weights(data,rgeom,physical_ids,surf):
    m=data['m'];groups={};joints=rgeom['joints'];jidx={int(j):i for i,j in enumerate(joints)}
    for q in map(int,np.asarray(physical_ids).ravel()):
        for n,i,nm,si in rgeom['lookup'][q]:
            assert si==rgeom['skin_index'];groups.setdefault(nm,{}).setdefault(i,[]).append(q)
    vals={int(q):[]for q in np.asarray(physical_ids).ravel()};scount=0
    for nm,mp in groups.items():
        n,p=surf[nm];a=p['attributes'];sets=range(sum(k.startswith('JOINTS_')for k in a));assert len(sets)>=1
        J=[read_rows(m,a[f'JOINTS_{s}'],mp)for s in sets];W=[read_rows(m,a[f'WEIGHTS_{s}'],mp)for s in sets];scount+=len(mp)
        jglobal=np.array(m.doc['skins'][m.nodes[n]['skin']]['joints'])
        for raw,phys in mp.items():
            j=np.concatenate([z[raw]for z in J]).astype(int);w=np.concatenate([z[raw]for z in W]).astype(float)
            assert j.min()>=0 and j.max()<len(jglobal) and np.isfinite(w).all() and w.min()>=0 and w.sum()>0
            w/=w.sum();v=np.zeros(len(joints));np.add.at(v,[jidx[int(z)]for z in jglobal[j]],w)
            assert len(phys)==1;vals[phys[0]].append(v)
    out=[];err=0.
    for q in np.asarray(physical_ids).ravel():
        x=np.array(vals[int(q)]);assert len(x)>0;err=max(err,float(np.max(np.sum(abs(x-x[0]),axis=1))));out.append(x[0])
    assert not(set(m._cache)&m.forbidden)
    return np.array(out).reshape((*np.asarray(physical_ids).shape,len(joints))),err,scount
def hair_set(m):
    groups=m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups'];roots=sorted(j for g in groups if g.get('comment')=='Hair' for j in g['bones']);assert len(roots)>0
    def which(j):
        while j not in roots:
            if j not in m.parent:return False
            j=m.parent[j]
        return True
    return {j for j in range(len(m.nodes))if which(j)}
POSES=(('Xplus12','x',12),('Zminus12','z',-12))
def pose_world(m,j,axis,deg):
    name=m.nodes[int(j)].get('name');assert name and sum(x.get('name')==name for x in m.nodes)==1
    R=Rotation.from_euler(axis,deg,degrees=True).as_matrix()
    return m.world(turn={name:R}),{name:R}
def LBS(P,W,joints,ibm,world):
    A=np.array([world[int(j)]for j in joints])@ibm;shape=P.shape
    v=P.reshape(-1,3);w=W.reshape(-1,len(joints));m=np.einsum('vj,jab->vab',w,A)
    return (np.einsum('vab,vb->va',m[:,:3,:3],v)+m[:,:3,3]).reshape(shape)
