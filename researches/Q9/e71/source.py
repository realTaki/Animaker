"""Exact authorized CC0 Siroino original native source and true source vertex/face lineage."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
ROOT=Path('${ANIMAKE_SIROINO_ORIGINAL_BUDGET_STUDY}');PATHS={'native':ROOT/'PC-original-copy.glb','lineage':ROOT/'PC-original-copy-lineage.npz','nativeOriginalSourceArrays':ROOT/'PC-source-private.npz','originalSourceReceipt':ROOT/'PC-source-receipt.json','priorContactReceipt':ROOT/'contact-identity.json'}
EXPECT={'native':'00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029','lineage':'ca6a91e4466257cf8a20e65a37f6bdd0a6618a3ff28e360c7365c3926cde15c1','nativeOriginalSourceArrays':'0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3','originalSourceReceipt':'99cc4e1111918b4249ef69892eec88835f9c5720e44d719764045718d27167be'}
def cfg():return json.load(open(D/'config.json'))
def read_source():
    for k,h in EXPECT.items():assert S(PATHS[k])==h
    source=PosedGLB(PATHS['native']);a=np.load(PATHS['lineage']);rest=source.parts();assert len(rest)==1 and rest[0].name==cfg()['sourceMesh'];rp=rest[0].points;F=rest[0].triangles
    ids=np.asarray(a['render_source_vertex'],int);src_ids=np.asarray(a['physical_source_face'],int);src_F=np.asarray(a['physical_source_F'],int)
    u,first,inv=np.unique(ids,return_index=True,return_inverse=True);assert np.array_equal(u,np.arange(8421)) and np.array_equal(ids,inv) and np.array_equal(F,a['render_I'])
    wf=inv[F];assert len(wf)==16704 and np.array_equal(wf,src_F)and np.array_equal(src_ids,np.arange(16704))
    original=np.load(PATHS['nativeOriginalSourceArrays']);assert np.array_equal(src_F,original['F'])and len(original['P'])==len(u)
    assert np.array_equal(rp,rp[first][inv])
    # True original source physical IDs (not a geometry-inferred approximate weld).
    P=rp[first];selected=np.all(P[wf][:,:,0]>=cfg()['regionRestXMinimumM'],axis=1)
    assert int(selected.sum())==2039 and np.isfinite(P).all()
    roi=np.unique(wf[selected]);graph=[set()for _ in P]
    for t in wf:
       for i,j in ((0,1),(0,2),(1,2)):a0,b0=int(t[i]),int(t[j]);graph[a0].add(b0);graph[b0].add(a0)
    exclusions=set()
    for i in roi:
       hood=set(graph[int(i)]);hood.update(j for a0 in graph[int(i)]for j in graph[a0]);hood.discard(int(i))
       exclusions.update((min(int(i),int(j)),max(int(i),int(j)))for j in hood)
    return source,{'rawRestP':rp,'sourcePhysicalP':P,'F':wf,'first':first,'inv':inv,'sourceFaceIDs':src_ids,'selected':selected,'roi':roi,'twoHopExclusions':exclusions}
def state(source,z,clip,time):
    r=source.parts(clip=clip,time=time);assert len(r)==1 and np.array_equal(z['inv'][r[0].triangles],z['F'])
    p=r[0].points;P=p[z['first']];dev=float(np.max(np.linalg.norm(p-P[z['inv']],axis=1)));assert dev<=1e-8 and np.isfinite(P).all()
    return P,dev
def proximity(P,z,radius):
    x=cKDTree(P).query_pairs(radius,output_type='ndarray')
    assert x.ndim==2 and x.shape[1]==2
    mask=np.zeros(len(P),bool);mask[z['roi']]=True
    x=x[mask[x].any(1)]
    return {tuple(sorted(map(int,p)))for p in x if tuple(sorted(map(int,p)))not in z['twoHopExclusions']}
