"""Actual known-compatible neutral mesh and donor authored displacement transfer; never decodes target movement."""
import collections,copy,hashlib,json,struct,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parent; QA=Path(__import__('os').environ['ANIMAKE_Q4E9_QA_DIR']);sys.path.insert(0,str(QA))
from posed_glb import PosedGLB
D=Path(__import__('os').environ['ANIMAKE_Q4E9_SOURCE_DIR']); NAMES=('Akari-Kira','Kimi'); PIN=('a1e886307bcaa2753e0e2377eb06c7eeedf47a01a2d4198b25a098695e69c27c','27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb'); K=(0,3); KEYS={'A':39,'I':40,'O':43}; NATIVE={x:'Fcl_MTH_'+x for x in KEYS}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hasharr(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def array_model(m):
    ps=m.doc['meshes'][0]['primitives']; at=ps[0]['attributes'];P=np.asarray(m.array(at['POSITION']),float);N=np.asarray(m.array(at['NORMAL']),float);UV=np.asarray(m.array(at['TEXCOORD_0']));F=[np.asarray(m.array(p['indices']),int).reshape(-1,3) for p in ps];return P,N,UV,F,ps
def make_map(P,Q,UV,UVQ,F,H):
    a,b=np.unique(F),np.unique(H);f=np.searchsorted(a,F);h=np.searchsorted(b,H)
    def keys(i,j,uv):
        adj=[set()for _ in i]
        for x,y,z in j:adj[x].update((y,z));adj[y].update((x,z));adj[z].update((x,y))
        q=list(map(tuple,uv[i]));k=[(v,tuple(sorted(q[z]for z in adj[x])))for x,v in enumerate(q)];g=collections.defaultdict(list)
        for x,v in enumerate(k):g[v].append(x)
        return g,k
    g,ak=keys(a,f,UV);hh,bk=keys(b,h,UVQ);assert {u:len(v)for u,v in g.items()}=={u:len(v)for u,v in hh.items()}
    pp,qq=P[a],Q[b];pi=np.array([ids[0]for ids in g.values()if len(ids)==1]);qi=np.array([hh[ak[i]][0]for i in pi]);p,q=pp[pi]-pp[pi].mean(0),qq[qi]-qq[qi].mean(0);G=np.linalg.lstsq(p,q,rcond=None)[0];t=qq[qi].mean(0)-pp[pi].mean(0)@G;pred=pp@G+t;M=np.zeros(len(a),int);marg=[]
    for key,aa in g.items():
        bb=hh[key];cost=np.linalg.norm(pred[aa,None]-qq[bb][None],axis=-1);i,j=linear_sum_assignment(cost);M[np.asarray(aa)[i]]=np.asarray(bb)[j]
        if len(aa)==2:marg.append(abs(cost[0,0]+cost[1,1]-cost[0,1]-cost[1,0])*1000)
    canon=lambda tt:collections.Counter(min(tuple(np.roll(x,-j))for j in range(3))for x in tt)
    assert len(np.unique(M))==len(b)==len(a) and canon(M[f])==canon(h)
    p,q=P[a],Q[b[M]];p=p-p.mean(0);q=q-q.mean(0);G=np.linalg.lstsq(p,q,rcond=None)[0];assert np.linalg.det(G)>0
    return a,b[M],G,{'V':len(a),'T':len(f),'twinGroups':len(marg),'minTwinMarginMM':min(marg)if marg else None,'affine':G.tolist(),'singular':np.linalg.svd(G,compute_uv=False).tolist(),'neutralCenteredResidualP95MM':float(np.percentile(np.linalg.norm(p@G-q,axis=1)*1000,95))}
def unit(x):
    s=np.linalg.norm(x,axis=-1,keepdims=True);return np.divide(x,s,out=np.zeros_like(x),where=s>1e-14)
def normals(P,F):
    T=P[F];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);out=np.zeros_like(P)
    for j in range(3):np.add.at(out,F[:,j],n)
    return unit(out)
def pair_groups(P,Q):
    # Paired rest physical coincidence only, require both source and target; no exported weld.
    par=np.arange(len(P));
    def root(i):
        while par[i]!=i:par[i]=par[par[i]];i=par[i]
        return i
    for i,j in cKDTree(P).query_pairs(1e-7,output_type='ndarray'):
        if np.linalg.norm(Q[i]-Q[j])<=1e-7:par[root(j)]=root(i)
    _,wi=np.unique([root(i)for i in range(len(P))],return_inverse=True);groups=[np.where(wi==x)[0]for x in range(wi.max()+1)]
    assert all(np.max(np.linalg.norm(P[g]-P[g[0]],axis=1))<=1e-7 and np.max(np.linalg.norm(Q[g]-Q[g[0]],axis=1))<=1e-7 for g in groups)
    return wi,groups
def append_glb(src,dst,deltas):
    raw=Path(src).read_bytes();n,typ=struct.unpack_from('<II',raw,12);assert typ==0x4e4f534a;n2,t2=struct.unpack_from('<II',raw,20+n);assert t2==0x004e4942;doc=json.loads(raw[20:20+n]);orig=raw[28+n:28+n+n2];b=bytearray(orig);root=doc['meshes'][0]
    def push(a):
        a=np.asarray(a,'<f4');assert np.isfinite(a).all();b.extend(b'\0'*((-len(b))%4));offset=len(b);b.extend(a.tobytes());v=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':a.nbytes,'target':34962});i=len(doc['accessors']);doc['accessors'].append({'bufferView':v,'byteOffset':0,'componentType':5126,'count':len(a),'type':'VEC3','min':a.min(0).tolist(),'max':a.max(0).tolist()});return i
    for key,(dp,dn) in deltas.items():
        ip,inorm=push(dp),push(dn)
        for p in root['primitives']:p['targets'].append({'POSITION':ip,'NORMAL':inorm})
        root['extras']['targetNames'].append('Animake_transfer_'+key)
        # Existing default omitted = zero for every target. Do not modify original preset bindings.
        if 'weights'in root:root['weights'].append(0.)
    doc['buffers'][0]['byteLength']=len(b);j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*((-len(j))%4);b.extend(b'\0'*((-len(b))%4));out=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b;Path(dst).write_bytes(out)
    return {'BIN_original_prefix_preserved':bytes(b[:len(orig)])==orig,'originalBINBytes':len(orig),'originalRootTargets':len(root['extras']['targetNames'])-len(deltas),'addedTargets':len(deltas),'sha256':sha(dst)}
def geom_delta_normals(P,N,F,dP,rows):
    g=normals(P,F);h=normals(P+dP,F);a=g[rows];b=h[rows];v=np.cross(a,b);c=np.einsum('ij,ij->i',a,b);W=N[rows].copy();u=np.cross(v,W);den=1+c;good=(den>1e-8)&(np.linalg.norm(a,axis=1)>.5)&(np.linalg.norm(b,axis=1)>.5);res=W.copy();res[good]=W[good]+u[good]+np.cross(v[good],u[good])/den[good,None];res[good]=unit(res[good]);res[(np.linalg.norm(v,axis=1)<1e-12)&(c>0)]=W[(np.linalg.norm(v,axis=1)<1e-12)&(c>0)];dn=np.zeros_like(P);dn[rows]=res-W;return dn

def main():
    t0=time.perf_counter();assert sha(ROOT/'protocol.md')==(ROOT/'protocol.sha256').read_text().split()[0];paths=[D/(x+'.vrm')for x in NAMES];assert [sha(p)for p in paths]==list(PIN);ms,mt=map(PosedGLB,paths);S,SN,SUV,SF,sps=array_model(ms);T,TN,TUV,TF,tps=array_model(mt)
    # Verify target read API in this script has only neutral arrays. Donor native controls below are explicit.
    A,B,material,global_maps,neutral=[],[],[],[],{}
    for k in K:
        a,b,G,c=make_map(S,T,SUV,TUV,SF[k],TF[k]);A.extend(a);B.extend(b);material.extend([k]*len(a));global_maps.extend([G]*len(a));neutral[str(k)]=c
    A,B,material,GM=np.asarray(A),np.asarray(B),np.asarray(material),np.asarray(global_maps);assert len(np.unique(A))==len(A)==len(np.unique(B));P,Q=S[A],T[B];srcidx=np.full(len(S),-1,int);srcidx[A]=np.arange(len(A));I=np.concatenate([srcidx[SF[k]]for k in K]);assert I.min()>=0
    W,groups=pair_groups(P,Q);GW=np.asarray([GM[g].mean(0)for g in groups]);p=np.asarray([P[g].mean(0)for g in groups]);q=np.asarray([Q[g].mean(0)for g in groups]);FI=W[I];assert not np.any(FI==np.roll(FI,1,axis=1));nS=normals(p,FI);nT=normals(q,FI);adj=[set()for _ in groups]
    for a,b,c in FI:adj[a].update((b,c));adj[b].update((a,c));adj[c].update((a,b))
    beginB=time.perf_counter();local=GW.copy();local_guard={'eligible':0,'fallback':0,'singular_min':[],'singular_max':[]};
    for i,r1 in enumerate(adj):
        r2=set().union(*(adj[x]for x in r1))-r1-{i};jj=np.asarray(sorted(r1)+sorted(r2),int);E=p[jj]-p[i];l=np.linalg.norm(E,axis=1);H=q[jj]-q[i];wt=np.asarray([1.]*len(r1)+[.5]*len(r2));keep=l>1e-7;E,H,wt=E[keep]/l[keep,None],H[keep]/l[keep,None],wt[keep];G=GW[i]
        if len(E)<3 or np.linalg.norm(nS[i])<.5 or np.linalg.norm(nT[i])<.5:local_guard['fallback']+=1;continue
        wt=wt/wt.sum();lhs=E.T@(wt[:,None]*E)+.25*np.outer(nS[i],nS[i])+.15*np.eye(3);rhs=E.T@(wt[:,None]*H)+.25*np.outer(nS[i],nT[i]*np.linalg.norm(nS[i]@G))+.15*G
        F=np.linalg.solve(lhs,rhs);sv=np.linalg.svd(F,compute_uv=False);
        if not np.isfinite(F).all()or np.linalg.det(F)<=0 or sv.min()<.45 or sv.max()>2.2:local_guard['fallback']+=1;continue
        local[i]=F;local_guard['eligible']+=1;local_guard['singular_min'].append(float(sv.min()));local_guard['singular_max'].append(float(sv.max()))
    local_time=time.perf_counter()-beginB;local_guard['singular_min']=min(local_guard['singular_min'],default=None);local_guard['singular_max']=max(local_guard['singular_max'],default=None)
    # Donor source actual authored native controls, source-only; target key data not read.
    source={};deltas={'A':{},'B':{}};Ffull=np.concatenate([TF[k]for k in K]);support=[];per_times={}
    outside=np.setdiff1d(np.arange(len(S)),A)
    for key,k in KEYS.items():
        ts=time.perf_counter();d=np.asarray(ms.array(sps[0]['targets'][k]['POSITION']),float);assert np.isfinite(d).all()and d.shape==S.shape
        gD=np.asarray([d[A[g]].mean(0)for g in groups]);err=max(float(np.max(np.linalg.norm(d[A[g]]-gD[i],axis=1)))*1000 for i,g in enumerate(groups));source[key]={'sourceNativeKey':NATIVE[key],'sourceNativeDeltaSHA':hasharr(d),'sourceMappedActiveV':int((np.linalg.norm(d[A],axis=1)>1e-7).sum()),'sourceOtherActiveV':int((np.linalg.norm(d[outside],axis=1)>1e-7).sum()),'sourceCoincidentGroupMaxDeviationMM':err}
        if err>.01:dump(ROOT/'results/source-prequalification-fail.json',source);raise ValueError('Actual donor paired rest group motion disagreement beyond frozen .01mm; fit abstains')
        support.extend(B[np.linalg.norm(d[A],axis=1)>1e-7]);
        for arm,mat in [('A',GW),('B',local)]:
            pdelta=np.zeros_like(T);pdelta[B]=np.einsum('gi,gij->gj',gD,mat)[W];n=geom_delta_normals(T,TN,Ffull,pdelta,B);assert np.isfinite(pdelta).all()and np.isfinite(n).all();deltas[arm][key]=(pdelta,n)
        per_times[key]=time.perf_counter()-ts
    support=np.unique(support);sel=np.isin(Ffull,support).any(1);one_ring=np.unique(Ffull[sel]);seam=[g for g in groups if len(np.unique(material[g]))==2];cross=[B[g]for g in seam];assert len(cross)>0
    np.savez_compressed(ROOT/'candidate-private/neutral-map-and-domain.npz',source_row=A,target_row=B,group=W,mapped_material=material,source_support_target_rows=support,source_support_one_ring=one_ring,global_group_transform=GW,local_group_transform=local)
    rec={'protocolSHA':sha(ROOT/'protocol.md'),'sourceNeutralQualificationSHA':sha(ROOT/'neutral-qualification.json'),'sourceSHA':list(PIN),'source_native_prequalification':source,'neutral_mapping':neutral,'paired_rest_group_count':len(groups),'paired_group_size_gt1':int(sum(len(g)>1 for g in groups)),'shared_skin_oral_group_count':len(seam),'local_transform_guard':local_guard,'local_map_creation_seconds':local_time,'three_evaluation_prepare_seconds':per_times,'mappedV':len(A),'supportV':len(support),'supportOneRingV':len(one_ring),'neutral_map_private_sha':sha(ROOT/'candidate-private/neutral-map-and-domain.npz'),'arms':{},'candidateTotalPreExportSeconds':time.perf_counter()-t0}
    for arm,z in deltas.items():
        dst=ROOT/f'candidate-private/{arm}-transfer.vrm';ra=time.perf_counter();ex=append_glb(paths[1],dst,z);ex['exportSec']=time.perf_counter()-ra;check=PosedGLB(dst);check_part=check.doc['meshes'][0]['primitives'];
        assert all(p0['attributes']==p1['attributes']and p0['indices']==p1['indices']and p0['targets']==p1['targets'][:len(p0['targets'])]for p0,p1 in zip(tps,check_part));assert np.array_equal(check.array(check_part[0]['attributes']['POSITION']),T);assert all(np.array_equal(check.array(check_part[0]['targets'][-len(KEYS)+j]['POSITION']),dp.astype('<f4'))and np.array_equal(check.array(check_part[0]['targets'][-len(KEYS)+j]['NORMAL']),dn.astype('<f4'))for j,(dp,dn)in enumerate(z.values()))
        ex['nativeReadbackExact']=True;ex['newTargetNonzeroRows']={k:int((np.linalg.norm(v[0],axis=1)>1e-7).sum())for k,v in z.items()};rec['arms'][arm]=ex
    rec['actualSourceOnlyCandidateSec']=time.perf_counter()-t0;dump(ROOT/'results/candidate-freeze.json',rec);print(json.dumps(rec,indent=2))
if __name__=='__main__':main()
