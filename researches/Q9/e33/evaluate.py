"""One prereg actual standard native consumer and official strict validation comparison."""
from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
from glb import S,SOURCE
D=Path(__file__).parent;J=lambda p:json.load(open(D/p))
for line in (D/'prereg.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
q=J('qualification.json');c=J('candidate-receipt.json');n=J('independent-native-readback.json');v=J('official-validation/receipt.json');b=J('held-render/receipt.json');cfg=J('config.json')
assert c['preregSHA256']==S(D/'prereg.sha256') and n['actualCandidateReceiptSHA256']==S(D/'candidate-receipt.json')
assert len(b['records'])==2*len(cfg['cases'])==28
for k,z in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{k}.npz')==z
roles={};rows={};evidence={}
def targets(x):
 return [z for z in x['diagnostics']if z['severity']=='error' and z['code']=='TL105' and any(k in z['message']for k in ['SECURITY_3D_MAX_SKINS_PER_SCENE','SECURITY_3D_MAX_BONES_PER_SKIN'])]
def other_err(x):
 return Counter(z['code']for z in x['diagnostics']if z['severity']=='error'and z not in targets(x))
for role,s in SOURCE.items():
 akey=role+'-A';bkey=role+'-B';src,cand=c['roles'][role]['actualSourceSHA256'],c['roles'][role]['actualCandidateSHA256']
 assert S(s['path'])==s['sha256']==src and S(D/'candidates'/f'{role}.glb')==cand and b['inputSHA256'][akey]==src and b['inputSHA256'][bkey]==cand
 mx=b['roles'][akey];my=b['roles'][bkey]
 nativeMetaExact=all(mx[k]==my[k]for k in ['actualNativeMeshCount','actualNativeV','actualNativeT','actualMorphMeshes','actualNativeNodes','actualAnimationNames'])
 R=[]
 for z in cfg['cases']:
  if z['role']!=role:continue
  x=next(w for w in b['records']if w['role']==role and w['arm']=='A'and w['sourceCase']==z);y=next(w for w in b['records']if w['role']==role and w['arm']=='B'and w['sourceCase']==z)
  a=np.load(D/'held-render'/f'{x["id"]}.npz')['color'];bb=np.load(D/'held-render'/f'{y["id"]}.npz')['color'];d=np.abs(a.astype(int)-bb.astype(int));nonbackground=int(np.any(np.abs(a[:,:,:3].astype(int)-[247,244,238])>2,axis=-1).sum())
  assert nonbackground>100
  R.append({'actualCase':z,'actualSourceFrame':x['id'],'actualCandidateFrame':y['id'],'actualOriginalNativeWorldSHA256':x['actualPoseWorldFloat32SHA256'],'actualCandidateNativeWorldSHA256':y['actualPoseWorldFloat32SHA256'],'actualPoseSHAExact':x['actualPoseWorldFloat32SHA256']==y['actualPoseWorldFloat32SHA256'],'actualSourceRGBASHA256':x['actualGBufferHashes']['color'],'actualCandidateRGBASHA256':y['actualGBufferHashes']['color'],'actualComparedRGBAPixelDiff':int(np.any(d!=0,axis=-1).sum()),'actualRGBAMaxDelta':int(d.max()),'actualRGBAMAE':float(d.mean()),'actualNonbackgroundPixels':nonbackground,'actualCameraAndNativeMorphSame':x['actualCameraTarget']==y['actualCameraTarget']and x['actualActiveMorphMeshes']==y['actualActiveMorphMeshes']and x['actualExplicitMorphRowsApplied']==y['actualExplicitMorphRowsApplied'],'actualDrawSame':x['actualRenderDrawCalls']==y['actualRenderDrawCalls']and x['actualRenderDrawTriangles']==y['actualRenderDrawTriangles'],'actualRenderMsA':x['actualRenderMilliseconds'],'actualRenderMsB':y['actualRenderMilliseconds']})
 rows[role]=R;vv=v['actualRoles'][role];assert vv['A']['actualInputSHA256']==src and vv['B']['actualInputSHA256']==cand
 va=vv['A']['actualReport'];vb=vv['B']['actualReport'];oa,ob=other_err(va),other_err(vb);ta,tb=targets(va),targets(vb)
 roles[role]={'actualOrdinaryNativeMetaExact':nativeMetaExact,'actualSourceFileBytes':c['roles'][role]['actualSourceBytes'],'actualCandidateFileBytes':c['roles'][role]['actualCandidateBytes'],'actualNativeSourceSkins':mx['actualUniqueLoadedSkeletons'],'actualCandidateLoadedSkeletons':my['actualUniqueLoadedSkeletons'],'actualLoadedSourceBoneMatricesBytes':mx['actualUniqueSkeletonBoneMatrixBytes'],'actualLoadedCandidateBoneMatricesBytes':my['actualUniqueSkeletonBoneMatrixBytes'],'actualOriginalLoadedPaletteCounts':mx['actualLoadedBoneCounts'],'actualCandidateLoadedPaletteCounts':my['actualLoadedBoneCounts'],'actualOriginalQualityParseMs':mx['actualQualityParseMilliseconds'],'actualCandidateQualityParseMs':my['actualQualityParseMilliseconds'],'actualThreeRepeatParseMs':{a:[z['actualColdParseMilliseconds']for z in b['parseTimings']if z['key']==role+'-'+a]+[b['roles'][role+'-'+a]['actualQualityParseMilliseconds']]for a in ['A','B']},'actualMedianQualityRenderMs':{a:float(np.median([z['actualRenderMilliseconds']for z in b['records']if z['role']==role and z['arm']==a]))for a in ['A','B']},'actualValidatorTargetErrorsA':len(ta),'actualValidatorTargetErrorsB':len(tb),'actualValidatorOtherErrorCountsA':dict(oa),'actualValidatorOtherErrorCountsB':dict(ob),'actualValidatorNoNewOtherErrorCounts':all(ob[k]<=oa[k]for k in ob),'actualOfficialValidA':va['valid'],'actualOfficialValidB':vb['valid'],'actualOfficialWarningCountsA':dict(Counter(z['code']for z in va['diagnostics']if z['severity']=='warning')),'actualOfficialWarningCountsB':dict(Counter(z['code']for z in vb['diagnostics']if z['severity']=='warning'))}
 evidence[role]={'actualTargetMessagesA':[z['message']for z in ta],'actualTargetMessagesB':[z['message']for z in tb],'actualSourceOfficialReportSHA256':vv['A']['actualReportSHA256'],'actualCandidateOfficialReportSHA256':vv['B']['actualReportSHA256']}
nr=n['roles'];gates={
'G1_sourceQualificationAndInputIdentity':q['allQualified']and len(c['roles'])==2,
'G2_allPositiveGlobalJointAndExactIBMBind':all(z['actualPositiveGlobalJointMatches']==z['actualPositiveSlots']==z['actualPositiveInverseBindRowMatches']for z in nr.values()),
'G3_zeroWeightValidAndWeightsExact':all(z['actualCandidateZeroWeightAllValidProven']and z['actualCandidateZeroWeightNonzeroLocalIndices']==0 and z['actualAllSkinWeightBytesExactNodes']==q['actualRoles'][k]['actualNativeSkins'] for k,z in nr.items()),
'G4_allNonSkinAndIndependentNativePosesExact':all(z['actualAllNonSkinReferencedSemanticsExact']and all(p['actualMaxPosedWorldErrorM']<=1e-10 and p['actualOriginalFloat32WorldSHA256']==p['actualCandidateFloat32WorldSHA256']for p in z['actualPoseComparisons'])for z in nr.values()),
'G5_standardGLTFLoaderFullWorldAndNativePixelExact':all(z['actualOrdinaryNativeMetaExact']and all(r['actualPoseSHAExact']and r['actualComparedRGBAPixelDiff']==0 and r['actualCameraAndNativeMorphSame']and r['actualDrawSame']for r in rows[k])for k,z in roles.items()),
'G6_realFileCompactionAndLegalPaletteLimits':all(z['actualCandidateFileBytes']<z['actualSourceFileBytes']and z['actualCandidateLoadedSkeletons']<=32 and max(z['actualCandidateLoadedPaletteCounts'])<=128 and sorted(z['actualCandidateLoadedPaletteCounts'])==sorted(q['actualRoles'][k]['actualProspectiveGroupCounts'])for k,z in roles.items()),
'G7_officialStrictNoTargetQuotaErrorsNoNewOtherErrorCounts':all(z['actualValidatorTargetErrorsA']>0 and z['actualValidatorTargetErrorsB']==0 and z['actualValidatorNoNewOtherErrorCounts']for z in roles.values())}
out={'scope':'Actual immutable user-owned Willow/Pilot standard lossless skin palette compaction, no source geometry/material/rig/animation change, strict official tool quotas unchanged. Other validation warnings/errors shown separately, no claim other engines. Native ordinary browser fixed no-cull skins from verified earlier e4 diagnostic.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualIndependentNativeSHA256':S(D/'independent-native-readback.json'),'actualOfficialStrictReceiptSHA256':S(D/'official-validation/receipt.json'),'actualHeldConsumerReceiptSHA256':S(D/'held-render/receipt.json'),'actualHeldConsumerCaptureWallSeconds':b['wallSeconds'],'roles':roles,'actualHeldRows':rows,'actualOfficialEvidence':evidence,'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
(D/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('GATES',gates,'ROLES',roles,flush=True)
