"""Original source-only contact groups and actual positive parent segment qualification, no subdivision."""
from pathlib import Path
import os,time,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
from crossing_witness_visibility import strict_segments
D=Path(__file__).parent
SOURCES={'Willow':('WILLOW_SOURCE','6dbfb16f49472451c39d489396e7d876bba6bd6720e206de64390028b3b07150'),'Akane':('AKANE_SOURCE','68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409')}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def w_parts(m,pose=None):
    pp=m.parts(clip='Willow_idle_turn_demo',time=pose)if pose is not None else m.parts();assert len(pp)==82
    out={}
    for k,p in enumerate(pp):
        if not p.name.startswith('Willow hair v2 |'):continue
        ids,iv=np.unique(p.triangles,return_inverse=True);out[k]=(p.points[ids],iv.reshape(-1,3),p.name, np.arange(len(p.triangles),dtype=int),ids)
    assert len(out)==34 and sum(len(a[1])for a in out.values())==12440
    return out
def a_parts(m):
    orig=next((p,n)for _,_,n,p in m.surfaces()if n=='Body/1');r,n=orig;assert r['material']==1
    x=next(a for a in m.parts()if a.name==n);F=x.triangles;u,inv=np.unique(F,return_inverse=True);ff=inv.reshape(-1,3);P=m.array(r['attributes']['POSITION'])[u];W=x.points[u]
    # Actual source native physical owner grouping by exact raw positions, retaining original RAW faces.
    U,ii,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);G=iv[ff]
    e=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);cnt,l=connected_components(coo_matrix((np.ones(len(e),'u1'),tuple(e.T)),shape=(len(U),len(U))).tocsr(),directed=False)
    sizes=np.bincount(l[G[:,0]]);order=sorted(range(cnt),key=lambda k:(-int(sizes[k]),float(U[l==k,0].mean()),k));lab=np.empty(cnt,int);lab[order]=np.arange(1,cnt+1);lab=lab[l];owner=lab[G[:,0]]
    assert cnt==23 and len(ff)==10945 and [(owner==j).sum()for j in (6,7)]==[528,528]
    # exact source identity of known non-ear physical ROI; prior source original ears6/7 excluded explicitly.
    out={}
    for k in range(1,cnt+1):
        if k in (6,7):continue
        ids=np.flatnonzero(owner==k);raw,local=np.unique(ff[ids],return_inverse=True)
        out[k]=(W[raw],local.reshape(-1,3),f'Body/1 native physical hair owner {k}',ids,u[raw])
    assert len(out)==21 and sum(len(a[1])for a in out.values())==9889
    return out
def select(groups):
    ps=[];fs=[];own=[];off=0
    elig={k:v for k,v in groups.items()if 40<=len(v[1])<=2000}
    for k,(P,F,*_)in elig.items():ps.append(P);fs.append(F+off);own.append(np.full(len(F),k,int));off+=len(P)
    P,F,O=np.vstack(ps),np.vstack(fs),np.concatenate(own);t=time.process_time()
    pairs=exact(P,F,np.ones(len(F),bool));p=pairs[O[pairs[:,0]]!=O[pairs[:,1]]];a,c=np.unique(np.sort(O[p],axis=1),axis=0,return_counts=True);results=sorted([(int(z),int(i),int(j))for (i,j),z in zip(a,c)],key=lambda z:(-z[0],z[1],z[2]));r=next((v for v in results if v[0]>=20),None)
    return r,{'eligible_source_owners':len(elig),'original_eligible_source_faces':len(F),'original_strict_cross_owner_pairs':len(p),'actual_positive_owner_pairs':len(results),'actual_source_selection_CPU_seconds':time.process_time()-t}
def verify_block(tag,left,right,source,pose,expected=None):
    pa,fa,na,lia,rawa=left;pb,fb,nb,lib,rawb=right
    triA=pa[fa];triB=pb[fb];area=lambda t:np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
    minarea=float(min(area(triA).min(),area(triB).min()));st=time.process_time();pair=cross_exact(pa,fa,pb,fb);P=np.vstack([pa,pb]);F=np.vstack([fa,fb+len(pa)]);glob=pair+np.array([0,len(fa)])
    s,q,detail=strict_segments(P,F,glob)if len(pair)else (np.empty((0,2,3)),np.empty(0,bool),{'maxPlaneResidualM':np.empty(0)})
    lengths=np.linalg.norm(s[:,1]-s[:,0],axis=1);g=[minarea>1e-16,len(pair)>=20,bool(len(pair)>0 and np.all(q)and np.isfinite(lengths).all()and lengths.min()>1e-10),expected is None or len(pair)==expected]
    x=D/'private'/f'{tag}-parent.npz';np.savez_compressed(x,pa=pa,fa=fa,pb=pb,fb=fb,original_pair=pair,original_segments=s,lia=lia,lib=lib,rawa=rawa,rawb=rawb)
    out={'block':tag,'source':source,'actual_native_clip_time_s':pose,'A_native_owner_face_count':len(fa),'B_native_owner_face_count':len(fb),'actual_original_parent_strict_pair_count':len(pair),'actual_qualified_original_segment_count':int(q.sum()),'actual_original_segment_raw_total_mm':float(np.nansum(lengths)*1000),'minimum_original_face_area_m2':minarea,'max_original_segment_plane_error_m':float(np.nanmax(detail['maxPlaneResidualM']))if q.any()else None,'original_source_face_lineage_hashes':[arsha(lia),arsha(lib)],'actual_original_raw_index_hashes':[arsha(fa),arsha(fb)],'actual_original_pose_world_hashes':[arsha(pa),arsha(pb)],'source_parent_private_input_sha256':sha(x),'gates':[bool(a)for a in g],'qualified':bool(all(g)),'source_contact_CPU_seconds':time.process_time()-st}
    print(tag,out,flush=True)
    return out
def main():
 out={};blocks=[]
 for name,(env,sig)in SOURCES.items():
    p=Path(os.environ[env]);assert sha(p)==sig;m=PosedGLB(p);groups=w_parts(m)if name=='Willow'else a_parts(m)
    if name=='Willow':assert m.clip_length('Willow_idle_turn_demo')==4.
    else:assert not m.doc.get('animations')
    selected,rec=select(groups);out[name]={**rec,'source_sha256':sig,'source_ordinary_hair_owner_count':len(groups),'selected':bool(selected)};print(name,out[name],selected,flush=True)
    if not selected:continue
    count,i,j=selected;out[name]['native_owner_selection_ids']=[i,j];out[name]['actual_source_owner_native_names']=[groups[i][2],groups[j][2]]
    blocks.append(verify_block(name+'-rest',groups[i],groups[j],name,None,count))
    if name=='Willow':
        p0=w_parts(m,1.375);assert np.array_equal(p0[i][1],groups[i][1])and np.array_equal(p0[j][1],groups[j][1])
        blocks.append(verify_block('Willow-1.375s',p0[i],p0[j],name,1.375))
 dump(D/'qualification.json',{'scope':'Actual original native cross-owner hair source positive cases, source original strict parent IDs/segments read. No subdivision or candidate, source reference labels explicitly known.','sources':out,'blocks':blocks,'all_source_pass':len(blocks)==3 and all(x['qualified']for x in blocks),'actual_child_faces_generated':0,'actual_child_strict_pairs_measured':0})
if __name__=='__main__':main()
