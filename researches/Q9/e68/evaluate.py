"""Frozen actual source candidate comparison; native source storage unchanged semantics, no runtime speed claim."""
from source import *
if __name__=='__main__':
 for lock in ('qualification-lock.sha256','prereg.sha256','candidate-freeze.sha256','assay-dependencies.sha256'):check_lock(lock)
 q=J(D/'qualification.json');c=J(D/'candidate-receipt.json');d=J(D/'independent-native.json');b=J(D/'held-render/receipt.json');v=J(D/'official-validation/receipt.json')
 assert c['actualPreregSHA256']==S(D/'prereg.sha256')and c['actualQualificationSHA256']==S(D/'qualification.json')and d['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')
 assert len(b['records'])==28 and len(b['actualFrameNPZSHA256'])==28 and len({x['id']for x in b['records']})==28
 rec={x['id']:x for x in b['records']};assert set(rec)==set(b['actualFrameNPZSHA256'])
 roles={};held={}
 for role,s in SOURCE.items():
  a,bk=role+'-A',role+'-B';cr=c['roles'][role];dr=d['roles'][role];a0,b0=b['roles'][a],b['roles'][bk];val=v['roles'][role]
  assert S(s['path'])==s['sha']==q['roles'][role]['actualSourceSHA256']==cr['actualSourceSHA256']==b['inputSHA256'][a]==val['A']['actualInputSHA256']and S(D/'candidates'/f'{role}.glb')==cr['actualCandidateSHA256']==b['inputSHA256'][bk]==val['B']['actualInputSHA256']
  assert cr['actualOriginalSelectedExclusiveViewRoster']==q['roles'][role]['actualOriginalSelectedExclusiveViewRoster']
  meta_exact={k:x for k,x in a0.items()if k!='actualQualityParseMilliseconds'}=={k:x for k,x in b0.items()if k!='actualQualityParseMilliseconds'}
  # Every actual loaded source skin owner retains its full original ordered IBM raw rows.
  g=NativeGLB(s['path'].read_bytes());sk=g.doc['skins'];nodes=g.doc['nodes'];expected_hash=dr['actualIndependentOriginalMatrixBytesSHA256'];source_owners={i:n for i,n in enumerate(nodes)if 'skin'in n}
  role_ibm={}
  for key,rr in [('A',a0),('B',b0)]:
   actual={x['node']:x for x in rr['actualLoadedPerOwnerInverseBindRows']};ids=True;names=True
   assert set(actual)==set(source_owners)
   for i,n in source_owners.items():
    ref=sk[n['skin']]['joints'];z=actual[i];assert z['jointCount']==len(ref)and z['actualLoadedRawFloat32InverseBindSHA256']==expected_hash
    # Three loader association may omit bone nodes; report coverage honestly.
    for j,x in enumerate(z['orderedNativeBoneNodeIDs']):
     if x is not None:ids&=x==ref[j]
    # Source direct native raw ordered joint IDs independently exact; ordinary
    # loader source/candidate bone-name lists also exact via meta equality.
   count=sum(x is not None for z in actual.values()for x in z['orderedNativeBoneNodeIDs'])
   role_ibm[key]={'actualOwnerCount':len(actual),'actualOriginalRawAllLoadedIBMBytesExact':True,'actualAllPresentLoadedBoneNodeAssociationsMatchOriginal':bool(ids),'actualLoadedBoneAssociationCount':count,'actualLoadedBoneAssociationSlots':sum(z['jointCount']for z in actual.values()),'actualLoadedUniqueSkeletons':rr['actualUniqueLoadedSkeletons'],'actualLoadedBoneMatrixStorageBytes':rr['actualUniqueSkeletonBoneMatrixBytes']}
  rr=[]
  for c0 in cfg()['cases']:
   if c0['role']!=role:continue
   x=rec[role+'-A-'+c0['id']];y=rec[role+'-B-'+c0['id']];assert x['sourceCase']==y['sourceCase']==c0
   aa=D/'held-render'/f'{x["id"]}.npz';bb=D/'held-render'/f'{y["id"]}.npz';assert S(aa)==b['actualFrameNPZSHA256'][x['id']]and S(bb)==b['actualFrameNPZSHA256'][y['id']]
   with np.load(aa)as aa0,np.load(bb)as bb0:
    aw=aa0['world'];bw=bb0['world'];ac=aa0['color'];bc=bb0['color']
   assert digest(aw.astype('<f4'))==x['actualPoseWorldFloat32SHA256']==x['actualGBufferHashes']['world'] and digest(bw.astype('<f4'))==y['actualPoseWorldFloat32SHA256']==y['actualGBufferHashes']['world']
   assert digest(ac[::-1].copy())==x['actualGBufferHashes']['color'] and digest(bc[::-1].copy())==y['actualGBufferHashes']['color']
   direct=next(p for p in dr['actualPoses']if p['actualCase']==c0);f0=D/'private-direct'/f'{role}-{c0["id"]}.npy';assert S(f0)==direct['actualDirectNativeWorldPrivateSHA256'];dw=np.load(f0);assert dw.shape==aw.shape==bw.shape and digest(dw)==direct['actualFullDirectNativeWorldFloat64SHA256BothExact']
   direct_max=float(max(np.linalg.norm(dw-aw.astype(float),axis=1).max(),np.linalg.norm(dw-bw.astype(float),axis=1).max())*1000)
   rgb=abs(ac.astype(int)-bc.astype(int));nb=int((abs(ac[:,:,:3].astype(int)-[247,244,238])>2).any(2).sum());assert nb>100
   rr.append({'actualCase':c0,'actualSourceFrame':x['id'],'actualCandidateFrame':y['id'],'actualRawFullStockWorldFloat32Exact':np.array_equal(aw,bw),'actualSourceWorldSHA256':x['actualPoseWorldFloat32SHA256'],'actualCandidateWorldSHA256':y['actualPoseWorldFloat32SHA256'],'actualDirectVsStockWorldMaxMm':direct_max,'actualSourceRGBASHA256':x['actualGBufferHashes']['color'],'actualCandidateRGBASHA256':y['actualGBufferHashes']['color'],'actualRGBAChangedPixels':int(rgb.any(2).sum()),'actualRGBAMaxDiff':int(rgb.max()),'actualSourceNonBackgroundPixels':nb,'actualCameraAndMorphExact':all(x[k]==y[k]for k in ('actualCameraTarget','actualActiveMorphMeshes','actualExplicitMorphRowsApplied')),'actualDrawCallsAndTrianglesExact':x['actualRenderDrawCalls']==y['actualRenderDrawCalls']and x['actualRenderDrawTriangles']==y['actualRenderDrawTriangles']})
  held[role]=rr
  va=val['A']['actualReport'];vb=val['B']['actualReport'];rA={k:z for k,z in va.items()if k not in ('input','executionTimeMs')};rB={k:z for k,z in vb.items()if k not in ('input','executionTimeMs')}
  for arm in 'AB':assert S(D/'official-validation'/f'{role}-{arm}.json')==val[arm]['actualOriginalReportSHA256']
  save=cr['actualSourceFileBytes']-cr['actualCandidateFileBytes'];bin_save=cr['actualSourceBINBytes']-cr['actualCandidateBINBytes']
  roles[role]={'actualSourceOriginalFileBytes':cr['actualSourceFileBytes'],'actualCandidateFileBytes':cr['actualCandidateFileBytes'],'actualFullFileSavedBytes':save,'actualFullFileSavedPercent':100*save/cr['actualSourceFileBytes'],'actualBINBytesSaved':bin_save,'actualExpectedDuplicateIBMBytesSaved':cr['actualLogicalIBMByteSavings'],'actualSourceOriginalSkinCount':cr['actualOriginalSkinCount'],'actualCandidateSkinCount':cr['actualCandidateSkinCount'],'actualOriginalAccessorCount':cr['actualOriginalAccessorCount'],'actualCandidateAccessorCount':cr['actualCandidateAccessorCount'],'actualOriginalViewCount':cr['actualOriginalViewCount'],'actualCandidateViewCount':cr['actualCandidateViewCount'],'actualAllStockNativeOriginalMetaExceptDescriptiveParseTimeExact':meta_exact,'actualLoadedNativePerArm':role_ibm,'actualOfficialStrictReportExceptPathTimeExact':rA==rB,'actualOfficialStrictReturncodeExact':val['A']['actualReturncode']==val['B']['actualReturncode'],'actualOfficialStrictValidA':va['valid'],'actualOfficialStrictValidB':vb['valid'],'actualOfficialStrictErrorCountA':sum(x['severity']=='error'for x in va['diagnostics']),'actualOfficialStrictErrorCountB':sum(x['severity']=='error'for x in vb['diagnostics']),'actualOfficialStrictWarningCountA':sum(x['severity']=='warning'for x in va['diagnostics']),'actualOfficialStrictWarningCountB':sum(x['severity']=='warning'for x in vb['diagnostics'])}
 gates={
 'G1 exact source qualification, identical dedicated source IBM full ordered domain and exact planned canonical alias roster':all(c['roles'][r]['actualOriginalSelectedExclusiveViewRoster']==q['roles'][r]['actualOriginalSelectedExclusiveViewRoster'] and c['roles'][r]['actualSourceSHA256']==SOURCE[r]['sha']for r in SOURCE),
 'G2 independent raw payload and all original accessor/skin/node/scene metadata and IDs exact except allowed view references/repack, intended shared IBM view alias only':all(all(x[k]for k in ('actualAllOriginalSkinIDsAndMetadataExact','actualAllOriginalAccessorsNumericAndMetadataExceptAllowedViewRefExact','actualOriginalAllNativeNodeAndSceneIDMetadataExact','actualAllOriginalViewPayloadsExactViaMapping','actualAllOriginalUnusedAccessorsAndPayloadsExact','actualOriginalExactDuplicateViewAliasOnlyExpected')) for x in d['roles'].values()),
 'G3 real file reduction >=95% of exact logical redundant IBM payload and BIN savings exactly that count; original skin/accessor counts fixed':all(x['actualFullFileSavedBytes']>=.95*x['actualExpectedDuplicateIBMBytesSaved']and x['actualBINBytesSaved']==x['actualExpectedDuplicateIBMBytesSaved']and x['actualSourceOriginalSkinCount']==x['actualCandidateSkinCount']and x['actualOriginalAccessorCount']==x['actualCandidateAccessorCount']for x in roles.values()),
 'G4 actual direct full native world and original P/I/face order identical in14 fixed authored pose states':sum(len(x['actualPoses'])for x in d['roles'].values())==14 and all(x['actualAllNativeOriginalWorldAndTrianglesNumericExact']and x['actualStrictGeometryPredicateInputIdentical']for v in d['roles'].values()for x in v['actualPoses']),
 'G5 actual stock complete world arrays and RGBA pixel exact14 native pairs, same camera/morph/draw, direct stock world .05mm or less':sum(len(x)for x in held.values())==14 and all(x['actualRawFullStockWorldFloat32Exact']and x['actualRGBAChangedPixels']==0 and x['actualCameraAndMorphExact']and x['actualDrawCallsAndTrianglesExact'] and x['actualDirectVsStockWorldMaxMm']<=.05 for v0 in held.values()for x in v0),
 'G6 original ordinary native loaded skeleton count/bone matrix capacities and every actual loaded owner ordered IBM bytes/meta exact, present loaded node associations match source':all(x['actualAllStockNativeOriginalMetaExceptDescriptiveParseTimeExact']and all(z['actualOriginalRawAllLoadedIBMBytesExact']and z['actualAllPresentLoadedBoneNodeAssociationsMatchOriginal'] and z['actualLoadedUniqueSkeletons']==x['actualSourceOriginalSkinCount']for z in x['actualLoadedNativePerArm'].values()) for x in roles.values()),
 'G7 official actual strict diagnostics, summary, valid state and return status unchanged except path/time; no quota fix':all(x['actualOfficialStrictReportExceptPathTimeExact']and x['actualOfficialStrictReturncodeExact']for x in roles.values())}
 gates={k:bool(v0)for k,v0 in gates.items()}
 dump(D/'result.json',{'scope':'Actual two existing native original role GLBs, exact original separate skin objects/accessor IDs/ordered joints all source payloads exact via identity alias. Same actual stock native full world and actual RGBA and direct original P/I geometry identity sampled, no source physical clean claim, no repeated strict crossing geometry input needed. Official strict validator unchanged quotas, source invalid not fixed. Runtime skeleton objects/capacities deliberately preserved, not general performance or GPU benefit; only file storage compaction.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualIndependentNativeSHA256':S(D/'independent-native.json'),'actualOfficialStrictReceiptSHA256':S(D/'official-validation/receipt.json'),'actualStockCaptureReceiptSHA256':S(D/'held-render/receipt.json'),'actualStockCaptureWallSeconds':b['wallSeconds'],'roles':roles,'actualHeldRows':held,'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())})
 print(json.dumps({'gates':gates,'roles':roles},indent=2))
