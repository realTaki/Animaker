"""Independent candidate identity and frozen actual stock source/candidate capture comparison."""
from source import *
from reorder import lock
import time
C=J(D/'config.json')
def proof(role,p):
 a=p.read_bytes();b=(D/'candidates'/f'{role}.glb').read_bytes();q=J(D/'qualification.json')['roles'][role];cr=J(D/'candidate-receipt.json')['roles'][role]
 assert H(a)==q['sourceSHA256']==cr['actualOriginalSHA256'] and H(b)==cr['actualCandidateSHA256']
 assert S(D/'private-permutations'/f'{role}.npz')==cr['actualPrivatePermutationDigest']
 d,ar,raw=analyze(role,a);d2,br,raw2=analyze(role,b,False);assert d==d2 and len(a)==len(b)
 rebuilt=bytearray(b);P={};m=Counter();out=[]
 for x,y,z in zip(ar,br,cr['actualRows']):
  ai=x['accessorID'];assert ai==y['accessorID']==z['accessorID'];k=f'a{ai}';p0=np.load(D/'private-permutations'/f'{role}.npz')[k];assert H(p0.tobytes())==z['newToOriginalMappingSHA256']
  assert np.array_equal(np.sort(p0),np.arange(len(raw[ai]))) and np.array_equal(raw2[ai][np.argsort(p0)],raw[ai])
  assert H(raw2[ai].tobytes())==z['newIndexSHA256']==y['actualRawIndexSHA256']
  assert x['actualOriginalCacheMisses']==q['actualRows'][len(out)]['actualOriginalCacheMisses']
  assert y['actualOriginalCacheMisses']==z['actualCandidateCacheMisses']
  # Independent explicit byte restoration proves even original JSON, nonselected binary,
  # sparse morphs, image bytes, unknown padding, rig and raw attribute payload untouched.
  o=x['candidateByteOffsetAbsolute'];rebuilt[o:o+raw[ai].nbytes]=raw[ai].tobytes()
  m.update(y['actualOriginalCacheMisses']);P[ai]=np.argsort(p0)
  out.append({'nodeID':x['nodeID'],'accessorID':ai,'originalIndexSHA256':x['actualRawIndexSHA256'],'candidateIndexSHA256':y['actualRawIndexSHA256'],'actualPermutationBijectionAndOrientedTrianglesExact':True})
 assert bytes(rebuilt)==a
 A=PosedGLB(p);B=PosedGLB(D/'candidates'/f'{role}.glb');sa=list(A.surfaces());sb=list(B.surfaces());assert sa==sb
 Q=D/'private-direct';r=[]
 for c in C['cases']:
  if c['role']!=role:continue
  aa=A.parts(clip=c['clip'],time=c['time'],morphs=c['morphs']);bb=B.parts(clip=c['clip'],time=c['time'],morphs=c['morphs']);assert len(aa)==len(bb)==len(sa)
  wp=[];p_hash=hashlib.sha256();i_hash=hashlib.sha256()
  for (node,pr,_,_),x,y in zip(sa,aa,bb):
   assert x.name==y.name and x.two_sided==y.two_sided and np.array_equal(x.points,y.points)
   ai=d['meshes'][d['nodes'][node]['mesh']]['primitives'][pr]['indices']
   assert np.array_equal(y.triangles[P[ai]],x.triangles)
   wp.append(x.points);p_hash.update(x.points.astype('<f8').tobytes());i_hash.update(x.triangles.astype('<i8').tobytes())
  f0=Q/f'{role}-{c["id"]}.npy';np.save(f0,np.vstack(wp).astype('<f8'))
  r.append({'case':c,'actualCompleteOriginalWorldFloat64SHA256':p_hash.hexdigest(),'actualOriginalRestoredOrderedFaceSHA256':i_hash.hexdigest(),'actualFullOriginalPredicateInputExact':True,'actualPrivateWorldSHA256':S(f0)})
 return {'actualCompleteGLBBytesAfterInverseRestoringIndexViewsExact':True,'actualCandidateOriginalSimulatedCacheMisses':dict(m),'actualRows':out,'actualDirectStates':r}
def direct():
 lock('candidate-freeze.sha256');(D/'private-direct').mkdir(exist_ok=False);r={}
 for role,(p,*_)in SOURCE.items():
  t=time.perf_counter();r[role]=proof(role,p);r[role]['wallSeconds']=time.perf_counter()-t;print(role,'direct',len(r[role]['actualDirectStates']),r[role]['wallSeconds'],flush=True)
 dump(D/'direct-native.json',{'roles':r,'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256')})
def final():
 for x in ('prereg.sha256','candidate-freeze.sha256'):lock(x)
 q=J(D/'qualification.json');cr=J(D/'candidate-receipt.json');dd=J(D/'direct-native.json');b=J(D/'held-render/receipt.json')
 assert len(b['records'])==40 and len(set(x['id']for x in b['records']))==40 and set(x['id']for x in b['records'])==set(b['actualFrameNPZSHA256'])
 rec={x['id']:x for x in b['records']};r={}
 for role in SOURCE:
  a0=b['roles'][role+'-A'];b0=b['roles'][role+'-B'];ta=dd['roles'][role];x=q['roles'][role];y=cr['roles'][role];T=x['actualOriginalTriangleCount'];m0=x['actualOriginalSimulatedMisses'];m1=ta['actualCandidateOriginalSimulatedCacheMisses'];assert m1==y['actualCandidateSimulatedMisses']
  assert b['inputSHA256'][role+'-A']==y['actualOriginalSHA256'] and b['inputSHA256'][role+'-B']==y['actualCandidateSHA256']
  for arm,meta in [('A',a0),('B',b0)]:
   I={z['nodeID']:z['originalIndexSHA256' if arm=='A'else 'candidateIndexSHA256']for z in ta['actualRows']}
   assert {z['nodeID']:z['sha256']for z in meta['actualLoadedIndexHashes']}==I
   assert meta['actualNativeT']==T and meta['actualOpaqueStockMaterials'] and meta['actualNativeMeshCount']==len(ta['actualRows'])
  metaEq={k:v for k,v in a0.items()if k not in ('actualLoadedIndexHashes','actualQualityParseMilliseconds')}=={k:v for k,v in b0.items()if k not in ('actualLoadedIndexHashes','actualQualityParseMilliseconds')}
  cases=[]
  for c in C['cases']:
   if c['role']!=role:continue
   a=rec[f'{role}-A-{c["id"]}'];z=rec[f'{role}-B-{c["id"]}'];assert a['sourceCase']==z['sourceCase']==c
   nw=[]
   for v in (a,z):
    f=D/'held-render'/f'{v["id"]}.npz';assert S(f)==b['actualFrameNPZSHA256'][v['id']]
    with np.load(f)as f0:nw.append((f0['world'],f0['color']))
    assert H(nw[-1][0].astype('<f4').tobytes())==v['actualGBufferHashes']['world'] and H(nw[-1][1][::-1].copy().tobytes())==v['actualGBufferHashes']['color']
   (aw,ac),(bw,bc)=nw
   D0=next(k for k in ta['actualDirectStates']if k['case']==c);f=D/'private-direct'/f'{role}-{c["id"]}.npy';assert S(f)==D0['actualPrivateWorldSHA256'];dw=np.load(f);assert H(dw.tobytes())==D0['actualCompleteOriginalWorldFloat64SHA256']and aw.shape==bw.shape==dw.shape
   diff=np.abs(ac.astype(int)-bc.astype(int));s=int((np.abs(ac[:,:,:3].astype(int)-[247,244,238])>2).any(2).sum())
   dmax=float(max(np.linalg.norm(dw-aw.astype(float),axis=1).max(),np.linalg.norm(dw-bw.astype(float),axis=1).max())*1000)
   cases.append({'id':c['id'],'sourceCase':c,'sourceFrame':a['id'],'candidateFrame':z['id'],'actualSourceNonBackgroundPixels':s,'actualWorldExact':np.array_equal(aw,bw),'actualDirectStockWorldMaxMm':dmax,'actualRGBAExact':not np.any(diff),'actualRGBAChangedPixels':int(np.any(diff,axis=2).sum()),'actualRGBAMaxDiff':int(diff.max()),'actualRGBAChangedMeanOverFullImage':float(diff.mean()),'actualSameCameraMorphAndDrawCounts':all(a[k]==z[k]for k in ('actualCameraTarget','actualActiveMorphMeshes','actualExplicitMorphRowsApplied','actualRenderDrawCalls','actualRenderDrawTriangles')),'actualRenderWallMsA':a['actualRenderMilliseconds'],'actualRenderWallMsB':z['actualRenderMilliseconds']})
  r[role]={'actualOriginalT':T,'actualOriginalStreamCount':x['actualOriginalPrimitiveStreams'],'actualOriginalFileBytes':y['actualFileBytesA'],'actualCandidateFileBytes':y['actualFileBytesB'],'actualCacheMissesA':m0,'actualCacheMissesB':m1,'actualACMRA':{k:v/T for k,v in m0.items()},'actualACMRB':{k:v/T for k,v in m1.items()},'actualLRU16ReductionFraction':1-m1['LRU16']/m0['LRU16'],'actualChangedTriangleRows':sum(k['actualChangedRows']for k in y['actualRows']),'actualRoleReorderWallSeconds':y['actualAllRoleBuildWallSeconds'],'actualGreedySubprocessWallSeconds':y['actualTotalGreedySubprocessSeconds'],'actualLoadedOriginalNonIndexMetaExact':metaEq,'actualCases':cases}
 lim=C['gates'];cases=[z for x in r.values()for z in x['actualCases']]
 gates={
 'G1 source qualification and all original oriented face permutations bijective; exact original GLB bytes when I restored':all(x['actualCompleteGLBBytesAfterInverseRestoringIndexViewsExact']and all(z['actualPermutationBijectionAndOrientedTrianglesExact']for z in x['actualRows'])for x in dd['roles'].values()) and q['qualified'],
 'G2 each actual source aggregate LRU16 simulation misses at least20% lower':all(x['actualLRU16ReductionFraction']>=lim['minLRU16RoleMissReductionFraction']for x in r.values()),
 'G3 every role independent LRU8/LRU32/FIFO16 miss total nonincrease':all(x['actualCacheMissesB'][m]<=lim['maxAlternateRoleRatio']*x['actualCacheMissesA'][m]for m in ('LRU8','LRU32','FIFO16')for x in r.values()),
 'G4 all20 fixed actual direct native full P and original stable ordered I exactly restored, equivalent strict geometry inputs; no source cleanliness claim':sum(len(x['actualDirectStates'])for x in dd['roles'].values())==20 and all(z['actualFullOriginalPredicateInputExact']for x in dd['roles'].values()for z in x['actualDirectStates']),
 'G5 actual20 ordinary native full-world, camera/morph/draw identical and direct-stock <=.05mm, every qualified material opaque and native loaded topology raw I/P mapping verified':len(cases)==20 and all(x['actualWorldExact'] and x['actualSameCameraMorphAndDrawCounts']and x['actualDirectStockWorldMaxMm']<=lim['maxDirectStockWorldMm']and x['actualSourceNonBackgroundPixels']>=lim['minNonBackgroundPixels']for x in cases)and all(x['actualLoadedOriginalNonIndexMetaExact']for x in r.values()),
 'G6 actual20 ordinary opaque stock RGBA exact (depth tie/order risk, no aesthetic or GPU claim)':len(cases)==20 and all(x['actualRGBAChangedPixels']<=lim['maximumRGBAChangedPixels']for x in cases),
 'G7 each original role candidate build <=60s; exact whole file length unchanged':all(x['actualRoleReorderWallSeconds']<=lim['maxReorderWallSecondsPerRole']and x['actualOriginalFileBytes']==x['actualCandidateFileBytes']for x in r.values())}
 gates={k:bool(v)for k,v in gates.items()};dump(D/'result.json',{'scope':'Actual original opaque native role and CC0 two density controls; fixed index-only oriented face permutation. Measured CPU simulated cache misses, NOT actual GPU performance or memory, no source contact cleanliness, no new default. Native exact source strict predicate input equality after inverse mapping, no repeated contact traversal. Ordinary exact tested renderer frames or failures; untested rendering/shader/picking/transparent/depth behaviors not certified.','roles':r,'actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualSourceQualificationSHA256':S(D/'qualification.json'),'actualNativeDirectSHA256':S(D/'direct-native.json'),'actualStockCaptureSHA256':S(D/'held-render/receipt.json'),'actualCaptureWallSeconds':b['wallSeconds'],'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())})
 print(json.dumps(gates,indent=2));print('Summary',[(k,v['actualLRU16ReductionFraction'],v['actualCacheMissesB'],[(c['id'],c['actualRGBAChangedPixels'])for c in v['actualCases']])for k,v in r.items()])
if __name__=='__main__':
 if sys.argv[1]=='direct':direct()
 elif sys.argv[1]=='final':final()
 else:raise ValueError('direct or final')
