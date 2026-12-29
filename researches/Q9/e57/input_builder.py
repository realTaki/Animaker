"""Actual original CC0 FBX producer only; isolates true native authored polygon identity from fitting input."""
from pathlib import Path
import sys,hashlib,json
from collections import Counter
import numpy as np
D=Path(__file__).parent;H=Path('${ANIMAKE_SIROINO_ORIGINAL_SOURCE}');sys.path.insert(0,str(H))
from donor_probe import patch_assets,mesh_data
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dh=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def cfg():return json.load(open(D/'qualify-config.json'))
if __name__=='__main__':
 for l in (D/'source-prequalification-lock.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 c=cfg();A=H/'private/Akane_1.1_patch.zip';assert S(A)==c['sourceAuthorizedArchiveSHA256']
 raw=patch_assets()[0]['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()==c['sourceOriginalFBXSHA256'];source=mesh_data(raw)
 O=D/'observed';O.mkdir(exist_ok=False);Q=D/'evaluator-private';Q.mkdir(exist_ok=False);rows={}
 for item in c['domains']:
    k=item['id'];s=source[k];P=np.asarray(s['P'],float);F=s['F'];T=np.asarray(s['T'],int);UV=np.asarray(s['TU'],float);M=np.asarray(s['TM'],int);N=np.asarray(s['TN'],float)
    ar=np.array([len(f)for f in F]);assert set(ar)=={3,4} and len(T)==int(np.sum(ar-2))and T.shape==(len(T),3)and UV.shape==(len(T),3,2)and N.shape==(len(T),3,3)and M.shape==(len(T),)
    assert np.isfinite(P).all()and np.isfinite(UV).all()and np.isfinite(N).all()
    # Exact source fan triangle rows are the original native polygons' actual facets.
    tri0=np.array([[f[0],f[i],f[i+1]]for f in F for i in range(1,len(f)-1)],int);assert np.array_equal(T,tri0)
    # Strictly preserve actual vertices, faces, winding, corner attributes and material while hiding original indexing/order.
    rng=np.random.default_rng(item['seed']);vertex=rng.permutation(len(P));iv=np.empty_like(vertex);iv[vertex]=np.arange(len(P));tri=rng.permutation(len(T));it=np.empty_like(tri);it[tri]=np.arange(len(T));rot=rng.integers(0,3,len(T));take=(np.arange(3)[None,:]+rot[:,None])%3;permT=np.take_along_axis(iv[T[tri]],take,axis=1);permUV=np.take_along_axis(UV[tri],take[:,:,None],axis=1);permN=np.take_along_axis(N[tri],take[:,:,None],axis=1)
    assert np.array_equal(P[vertex][permT],P[T[tri]][np.arange(len(T))[:,None],take])and np.array_equal(permUV,UV[tri][np.arange(len(T))[:,None],take])and np.array_equal(permN,N[tri][np.arange(len(T))[:,None],take])
    pol=np.repeat(np.arange(len(F)),ar-2);arity=ar[pol][tri];pair=np.asarray([it[np.flatnonzero(pol==j)]for j in np.flatnonzero(ar==4)],int);pair=np.sort(pair,axis=1);pair=pair[np.argsort(pair[:,0])]
    # Actual pre-shuffle adjacency/native polygon truth only evaluator. No original IDs, grouping, arity or seed fed to fitting algorithm.
    np.savez_compressed(O/f'{k}.npz',P=P[vertex],T=permT,UV=permUV,N=permN,M=M[tri])
    np.savez_compressed(Q/f'{k}.npz',actualOriginalVertexOrdinal=vertex,actualOriginalTriangleOrdinal=tri,actualOriginalTriangleCornerCyclicShift=rot,actualOriginalNativePolygonOrdinal=pol[tri],actualOriginalNativePolygonArity=arity,actualOriginalNativeTrueQuadPairShuffledTriangleIDs=pair)
    rows[k]={'actualOfficialSourceV':len(P),'actualOfficialSourceT':len(T),'actualOriginalNativePolygonCountByArity':dict(Counter(ar.tolist())),'actualSourceTrueOriginalQuadCountMetadataOnly':int((ar==4).sum()),'actualObservedSanitizedNPZSHA256':S(O/f'{k}.npz'),'actualPrivateEvaluatorTruthNPZSHA256':S(Q/f'{k}.npz'),'actualOriginalSourceFacetPHash':dh(P.astype('<f8')),'actualOriginalDeterministicFanTHash':dh(T.astype('<i8')),'actualOriginalSourceCornerUVHash':dh(UV.astype('<f8')),'actualOriginalSourceCornerNHash':dh(N.astype('<f8')),'actualObservedPermutationAndCornerAttributesVerifiedExact':True,'actualFitterContainsOriginalNativePolygonIdentity':False}
 print(k,rows[k],flush=True)
 (D/'source-lineage.json').write_text(json.dumps({'scope':'Actual original authored CC0 native Akane PC FBX. True original polygon array used only by producer to deterministic source fan-triangulate exact native faces and generate private evaluator pair IDs; not supplied to fitter. No synthetic geometry, original P/T corners/UV/normal/material exact, vertex and triangle rows independently shuffled plus cyclic corner rotations preserve physical triangle orientation. Solver receives P,T,UV,N,M only, never original row/vertex ordinals, seed or native polygon grouping. Original FBX source remains untouched.','actualOriginalFBXSHA256':c['sourceOriginalFBXSHA256'],'actualOriginalArchiveSHA256':S(A),'actualSourceLicense':'CC0 creator Akane https://booth.pm/ja/items/8861598','roles':rows},indent=2)+'\n')
