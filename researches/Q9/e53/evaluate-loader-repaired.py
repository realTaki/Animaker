"""Independent actual owner ranges, native original pose source, actual stock color and draw gates."""
from source_qualified import *
import statistics
J=lambda f:json.load(open(D/f))
for l in (D/'candidate-freeze.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert S(D/p)==h
r=J('candidate-receipt.json');b=J('held-render/receipt.json');q=J('runtime-source-qualification.json');s=J('structural-qualification-repaired.json')['roles']['Willow'];c=J('held-config.json')
assert S(SOURCE['Willow']['path'])==SOURCE['Willow']['sha']==r['actualOriginalSourceSHA256']==b['actualSourceSHA256']==q['actualSourceGLBSHA256']
assert b['actualCandidateReceiptSHA256']==S(D/'candidate-receipt.json')and b['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')
assert len(b['records'])==16 and len({x['id']for x in b['records']})==16 and len(b['actualFrameNPZSHA256'])==16
for f,h in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{f}.npz')==h
# Independent raw source geometry/attribute byte and original numeric index identity, source remains immutable.
g=PosedGLB(SOURCE['Willow']['path']);typed=NativeGLB(SOURCE['Willow']['path'].read_bytes());raw=list(g.surfaces());by={n:(k,name,p)for n,k,name,p in raw};normalization=Counter()
# Map standard native attributes to ordinary Three typed attributes; all actual Willow source layouts known.
ATTR={'POSITION':'position','NORMAL':'normal','JOINTS_0':'skinIndex','WEIGHTS_0':'skinWeight','TEXCOORD_0':'uv','COLOR_0':'color'}
rg={x['groupID']:x for x in r['actualOwnerRangesAndGeometry']};assert len(rg)==len(s['actualStructuralMultiGroups'])==24
owners=set();idx=0;verts=0;rows=[]
for a in s['actualStructuralMultiGroups']:
 z=rg[a['groupID']];expect=a['sourceOwners'];actual=z['actualOriginalOwnerRanges'];assert len(expect)==len(actual)
 vo=0;io=0
 for x,y in zip(expect,actual):
    assert x['node']==y['node'] and x['actualV']==y['actualOriginalVertexCount']and x['actualT']==y['actualOriginalTriangleCount'] and vo==y['actualCombinedVertexOffset']and io==y['actualCombinedIndexOffset']
    assert y['actualRawAttributesAndRebasedIndicesExact']and y['actualOriginalNumericIndexU32SHA256']==x['actualOriginalNativeIndexU32Hash']
    n=x['node'];assert n not in owners;owners.add(n);_,name,p=by[n]
    ti=g.triangles(name,p).astype('<u4');assert dh(ti)==y['actualOriginalNumericIndexU32SHA256']
    for k,a0 in p['attributes'].items():
       assert ATTR[k]in y['actualAllOriginalRawAttributeByteSHA256'];arr=typed.array(a0);expected=y['actualAllOriginalRawAttributeByteSHA256'][ATTR[k]]
       if k=='WEIGHTS_0':
        # Stock GLTFLoader calls SkinnedMesh.normalizeSkinWeights() on original load;
        # compare the exact resulting Float32 source array, not a fictional unchanged loaded file encoding.
        f=arr.astype(float);den=abs(f[:,0])+abs(f[:,1])+abs(f[:,2])+abs(f[:,3]);assert np.min(den)>0
        actual=(f*(1./den)[:,None]).astype('<f4');assert dh(actual)==expected,(n,k)
        normalization['actualStockSourceWeightNormalizationExactOwners']+=1
        normalization['actualFileWeightRawBytesAlreadyEqualStockSourceLoadedOwners' if dh(arr)==expected else 'actualFileWeightRawBytesDifferOnlyViaExactStockSourceLoaderNormalizationOwners']+=1
       else:
        assert dh(arr)==expected,(n,k);normalization['actualOtherRawOriginalSourceAttributeAccessorBytesExactCount']+=1
    vo+=x['actualV'];io+=x['actualT']*3;idx+=io-(io-x['actualT']*3);verts+=x['actualV']
 assert vo==z['actualMergedV']==a['actualOriginalV']and io//3==z['actualMergedT']==a['actualOriginalT']and z['actualReusesExistingSourceSkeleton'];rows.append({'groupID':z['groupID'],'actualOwnerCount':len(actual),'actualV':vo,'actualT':io//3,'actualSourceNumericIndicesAndAllNamedVertexAttributeBytesIndependentlyExact':True})
assert len(owners)==r['actualGroupedOwners']==184 and verts==r['actualCandidateGroupedV']==132573 and idx//3==r['actualCandidateGroupedT']==232516
# Same source direct native posed coordinates independently read, not reconstructed from the browser.
results=[]
for case in c['cases']:
 p=g.parts(clip=case['clip'],time=case['time'],morphs=case['morphs']);assert [x.name for x in p]==[name for n,z,name,pr in raw]
 xyz=np.concatenate([x.points for x in p]);assert xyz.shape==(183038,3)
 aa=next(x for x in b['records']if x['arm']=='A'and x['actualCase']==case);bb=next(x for x in b['records']if x['arm']=='B'and x['actualCase']==case)
 ar=np.load(D/'held-render'/f'{aa["id"]}.npz');br=np.load(D/'held-render'/f'{bb["id"]}.npz');ap=ar['world'];bp=br['world'];assert ap.shape==xyz.shape==bp.shape
 assert dh(ap)==aa['actualWorldF32SHA256']and dh(bp)==bb['actualWorldF32SHA256']
 errA=float(np.linalg.norm(ap.astype(float)-xyz,axis=1).max()*1000);errB=float(np.linalg.norm(bp.astype(float)-xyz,axis=1).max()*1000)
 diff=np.abs(ar['color'].astype(int)-br['color'].astype(int));nonbg=int(np.any(abs(ar['color'][:,:,:3].astype(int)-np.array([247,244,238]))>2,axis=-1).sum());assert nonbg>100
 results.append({'actualCase':case,'actualSourceFrame':aa['id'],'actualBatchFrame':bb['id'],'actualOriginalAndBatchAllSourceOwnerMappedWorldF32Exact':np.array_equal(ap,bp),'actualSourceReaderParityMaxMmA':errA,'actualSourceReaderParityMaxMmB':errB,'actualOriginalWorldSHA256':aa['actualWorldF32SHA256'],'actualBatchWorldSHA256':bb['actualWorldF32SHA256'],'actualSourceRGBA':aa['actualGBufferHashes']['color'],'actualBatchRGBA':bb['actualGBufferHashes']['color'],'actualChangedRGBAPixelCount':int(np.any(diff!=0,axis=-1).sum()),'actualRGBAChangedMax':int(diff.max()),'actualRGBAMAE':float(diff.mean()),'actualNonBackgroundSourcePixelCount':nonbg,'actualSourceDrawCalls':aa['actualDrawCalls'],'actualBatchDrawCalls':bb['actualDrawCalls'],'actualSourceDrawTriangles':aa['actualDrawTriangles'],'actualBatchDrawTriangles':bb['actualDrawTriangles'],'actualCameraAndMorphSame':aa['actualCamera']==bb['actualCamera']and aa['actualActiveMorphMeshCount']==bb['actualActiveMorphMeshCount']and aa['actualExplicitMorphRows']==bb['actualExplicitMorphRows'],'actualRendererQualityMs':{'A':aa['actualRenderMs'],'B':bb['actualRenderMs']}})
tim={a:{k:statistics.median([x[k]for x in b['warmTimings']if x['arm']==a])for k in ('actualPoseCameraMs','actualVisibilitySwitchMs','actualRenderMs','actualCombinedMs')}for a in 'AB'}
assert len(b['warmTimings'])==32
gates={
'G1 actual source structural/runtime-qualified original owner roster unchanged and no Pilot forced batch':q['actualSourceOwnerCount']==215 and len(q['actualGroups'])==24 and all(x['actualRuntimeSourceAllVerified']for x in q['actualGroups']) and J('structural-qualification-repaired.json')['roles']['Pilot']['actualStructuralPotentialDrawSavings']==0,
'G2 actual original 184 independent owner raw attributes and numeric source triangle ID sequence exact original ranges, no new skin domain':len(owners)==184 and all(x['actualSourceNumericIndicesAndAllNamedVertexAttributeBytesIndependentlyExact']for x in rows)and r['actualBatchNewSkeletonObjectCount']==0,
'G3 actual native A/B full original owner mapped world F32 array exact for every held source pose, independent direct source parity <=.05mm and same camera/morph':all(z['actualOriginalAndBatchAllSourceOwnerMappedWorldF32Exact']and max(z['actualSourceReaderParityMaxMmA'],z['actualSourceReaderParityMaxMmB'])<=.05 and z['actualCameraAndMorphSame']for z in results),
'G4 actual same stock original A and B pixel RGBA exact in all eight cases':all(z['actualChangedRGBAPixelCount']==0 for z in results),
'G5 actual full original stock body triangle draw count exactly unchanged (326632) and actual calls at least half reduction across all eight poses':all(z['actualSourceDrawTriangles']==z['actualBatchDrawTriangles']==326632 and z['actualBatchDrawCalls']<=.5*z['actualSourceDrawCalls']for z in results),
'G6 actual source original mesh/material/parent/visibility/frustum and rest world restored, no authoring mutation or new skeleton':b['actualSourceOriginalParentGeometryMaterialObjectsAndFlagsRestored']and b['actualTemporaryMergedMeshesRemoved']==24 and b['actualSourceOwnersAfterRestoration']==215 and b['actualSourceRestoredWorldFloat32SHA256']==r['actualNativeRestWorldFloat32SHA256BothExact'],
'G7 record actual complete extra runtime attribute/index allocation and warm fixed-order timing receipts, no speed requirement':r['actualAdditionalBatchAttributeAndIndexBytes']>0 and len(b['warmTimings'])==32 and all(z['actualDrawCalls']==(215 if z['arm']=='A'else 55)and z['actualDrawTriangles']==326632 for z in b['warmTimings'])
}
gates={k:bool(v)for k,v in gates.items()}
out={'scope':'Actual stock-only reversible native draw batching on original Willow. All original independently editable meshes survive and original geometry physically unchanged, native source vs B mapped numeric P/I and rig identity checked. Existing material names excluded only from stock-equivalent grouping; no custom owner shader/picking/outline assumptions. Actual full stock opaque renderer at fixed native source poses. Original A/B source shape unchanged; same original source face physical predicate inputs when mapped; no clean topology verdict. Warm CPU/SwiftShader descriptive, extra retained batch CPU arrays counted, not total GPU memory. Pilot source no qualified multi group.','actualOriginalSourceSHA256':SOURCE['Willow']['sha'],'actualPreregSHA256':S(D/'prereg.sha256'),'actualSourceRuntimeQualificationSHA256':S(D/'runtime-source-qualification.json'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualNativeCaptureSHA256':S(D/'held-render/receipt.json'),'actualNativeCaptureAndBuildWallSeconds':b['actualCaptureAndBuildWallSeconds'],'actualIndependentGroupedSourceOwnerAttributesAndRanges':rows,'actualIndependentOriginalFileVsOrdinaryLoadedSourceWeightScope':dict(normalization),'actualOriginalEvaluatorRepairLockSHA256':S(D/'evaluator-repair-lock.sha256'),'actualAdditionalBatchCPUAttributeIndexBytes':r['actualAdditionalBatchAttributeAndIndexBytes'],'actualSourceRetainedCPUAttributeIndexBytes':r['actualWholeSourceRetainedAttributeAndIndexBytes'],'actualBatchConstructionMilliseconds':r['actualConstructionMilliseconds'],'actualCandidateVerificationMilliseconds':r['actualOwnerVerificationMilliseconds'],'actualSourceOwnerCount':215,'actualOriginalSourceOwnerCountAfterRestore':b['actualSourceOwnersAfterRestoration'],'actualWarmMatchedMedianMilliseconds':tim,'actualHeldRows':results,'actualNativeRestorationExact':gates[list(gates)[5]],'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
(D/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('actual gates',gates,'actual warm',tim,'actual distinct',len(set(z['actualOriginalWorldSHA256']for z in results)),'actual altered pixels',[z['actualChangedRGBAPixelCount']for z in results],flush=True)
