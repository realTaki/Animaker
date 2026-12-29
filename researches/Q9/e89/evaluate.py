"""Exact first endpoint and held evaluation of the frozen actual native source-known bases."""
from source import *
from basis import lock
from strict_crossing_gate import exact
import time
def metric(e):
 e=np.asarray(e,float);assert len(e)>0 and np.isfinite(e).all()
 return {'RMS':float(np.sqrt(np.mean(e**2))),'P95':float(np.percentile(e,95)),'max':float(e.max())}
def normrows(v):
 l=np.linalg.norm(v,axis=1);ok=np.isfinite(v).all(axis=1)&(l>1e-10);y=np.zeros_like(v);y[ok]=v[ok]/l[ok,None];return y,ok
def angular(v,w,valid=None):
 a,aa=normrows(v);b,bb=normrows(w);scope=np.ones(len(v),bool)if valid is None else valid;ok=aa&bb&scope
 e=np.rad2deg(np.arccos(np.clip((a[ok]*b[ok]).sum(1),-1,1)));d=metric(e)if len(e)else {'RMS':None,'P95':None,'max':None}
 return {**d,'activeCount':int(scope.sum()),'comparedCount':int(ok.sum()),'invalidSourceRows':int((scope&~aa).sum()),'invalidCandidateRows':int((scope&~bb).sum())}
def mapped(case,mp):
 src=case['morphs'];out={}
 if mp is None:return dict(src)
 for n,w in src.items():
  if n in mp['coefficients']:
   for bn,c in zip(mp['basisNames'],mp['coefficients'][n]):out[bn]=out.get(bn,0.0)+c*w
  else:
   assert n in mp['passThroughNames'];out[n]=w
 return out
def endpoint_rows(role,p,z,names,ix,cache,m,mp):
 g=J(D/'held-config.json');node=z['node'];pr=m.doc['meshes'][0]['primitives'][0];nms=m.morph_names(node);base=p.array(z['pr']['attributes']['NORMAL']);first=z['first'];inv=z['inv']
 B=np.asarray([m.array(pr['targets'][nms.index(n)]['POSITION'])for n in mp['basisNames']]);N=np.asarray([m.array(pr['targets'][nms.index(n)]['NORMAL'])for n in mp['basisNames']]);rows=[]
 for i in ix:
  n=names[i];w=np.asarray(mp['coefficients'][n],float);P=np.tensordot(w,B,axes=1);NN=np.tensordot(w,N,axes=1)
  src=cache[(i,'POSITION')];sn=cache[(i,'NORMAL')];u=src[first];v=P[first];orig=np.linalg.norm(u,axis=1)*1000.;dest=np.linalg.norm(v,axis=1)*1000.;active=orig>g['sourceActivePMm'];inactive=~active;err=np.linalg.norm(u-v,axis=1)*1000.
  assert active.any()and inactive.any()
  angmask=active[inv]|(np.linalg.norm(sn,axis=1)>g['sourceActiveNDelta']);ang=angular(base+sn,base+NN,angmask);e=metric(err[active]);rr=metric(orig[active])['RMS']
  rows.append({'actualSourceControl':n,'actualSourcePhysicalActiveCount':int(active.sum()),'actualInactivePhysicalCount':int(inactive.sum()),'actualSourceActivePDeltaRMSMm':rr,'activePhysicalPErrorMm':e,'activeRelativePhysicalPRMS':float(e['RMS']/rr),'wholePhysicalPErrorMm':metric(err),'inactiveCandidatePAmplitudeMm':metric(dest[inactive]),'inactivePErrMm':metric(err[inactive]),'actualInactiveCandidateDisplacementAbovePoint2mm':int((dest[inactive]>.2).sum()),'actualActiveCornerNormalAngleDeg':ang,'actualCandidateSourcePDeltaPhysicalDuplicateMaxM':float(np.linalg.norm(P-v[inv],axis=1).max()),'actualWorstSourcePhysicalVertexID':int(err.argmax())})
 return rows
def normals(m,z,morphs,c):
 node=z['node'];d=m.doc;pr=d['meshes'][0]['primitives'][0];n=m.array(pr['attributes']['NORMAL']).copy();names=m.morph_names(node)
 for name,w in morphs.items():n+=w*m.array(pr['targets'][names.index(name)]['NORMAL'])
 moved=m._at_time(c['clip'],c['time'])if c['clip']else {};place=m.world(moved=moved);skin=d['skins'][0];M=np.array([place[j]for j in skin['joints']])@m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
 w=m.array(pr['attributes']['WEIGHTS_0']);w=w/w.sum(1,keepdims=True);j=m.array(pr['attributes']['JOINTS_0']).astype(int);a=np.einsum('vj,vjab->vab',w,M[j,:,:][:,:,:3,:3]);return np.einsum('vab,vb->va',a,n)
def identities(P,F,eps):
 pairs=exact(P,F,np.ones(len(F),bool));p={tuple(map(int,a))for a in pairs};assert len(p)==len(pairs);T=P[F];A=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);return p,set(map(int,np.flatnonzero(A<=eps))),float(A.min())
def pairarr(p):return np.asarray(sorted(p),'<i8').reshape(-1,2)
def imetrics(a,b):
 m=a['mask'][...,0]>127;n=b['mask'][...,0]>127;assert m.any()and n.any()and (m&n).any();d=abs(a['color'][...,:3].astype(float)-b['color'][...,:3].astype(float));nd=abs(a['normal'][...,:3].astype(float)-b['normal'][...,:3].astype(float))
 return {'actualSourceMaskPixels':int(m.sum()),'actualCandidateMaskPixels':int(n.sum()),'actualMaskIoU':float((m&n).sum()/(m|n).sum()),'actualCommonRGBMAE255':float(d[m&n].mean()),'actualCommonDiagnosticNormalRGBMAE255':float(nd[m&n].mean()),'actualStockRGBAExact':bool(np.array_equal(a['color'],b['color']))}
def load_capture(rdir,r,role,arm,c):
 key=role+'-'+arm+'-'+c['id'];rr=next(x for x in r['records']if x['id']==key);f=rdir/(key+'.npz');assert S(f)==r['actualFrameNPZSHA256'][key] and rr['sourceCase']==c
 z=np.load(f);a={k:z[k]for k in z.files};z.close();assert digest(a['world'].astype('<f4'))==rr['actualNativeWorldFloat32SHA256'];return rr,a
if __name__=='__main__':
 for k in ('prereg.sha256','candidate-freeze.sha256','source-dependencies.sha256','run-dependencies.sha256'):lock(k)
 t=time.perf_counter();c=J(D/'held-config.json');th=c['thresholds'];ca=J(D/'candidate-receipt.json');Q=J(D/'qualification.json');rdir=D/'held-render';r=J(rdir/'receipt.json');out=D/'private-evaluation';out.mkdir(exist_ok=False)
 assert len(r['records'])==42 and len({x['id']for x in r['records']})==42 and set(r['actualFrameNPZSHA256'])=={x['id']for x in r['records']}
 assert all(S(rdir/(k+'.npz'))==v for k,v in r['actualFrameNPZSHA256'].items())
 assert all(S(rdir/(k+'-loaded-W.bin'))==v for k,v in r['actualLoadedWeightSHA256'].items())
 output={}
 for role in cfg()['roles']:
  src,z,names,ix,ac,vi,cache=original(role);maps={'source':None};models={'source':src};paths={'source':s61.paths(role)['native']};meta={};ends={}
  for arm in ('A','B'):
   f=D/'candidates'/f'{role}-{arm}.glb';mf=D/'candidates'/f'{role}-{arm}-map.json';assert S(f)==ca['roles'][role][arm]['candidateSHA256']and S(mf)==ca['roles'][role][arm]['mapSHA256']
   models[arm]=s61.PosedGLB(f);maps[arm]=J(mf);paths[arm]=f;ends[arm]=endpoint_rows(role,src,z,names,ix,cache,models[arm],maps[arm])
  sr=r['roles'][role+'-source'];assert sr['actualMorphNames']==names and sr['actualNode']==z['node']and sr['actualJointCount']==60
  for arm in ('source','A','B'):
   rec=r['roles'][role+'-'+arm];assert S(paths[arm])==r['inputSHA256'][role+'-'+arm]
   exactScene=all(rec[k]==sr[k]for k in sr if k not in ('actualMorphNames','actualMorphAttributes'))
   mp=maps[arm];mo=models[arm];nms=mo.morph_names(z['node']);assert rec['actualMorphNames']==nms
   if arm=='source':ok=True;basisok=True
   else:
    retained=mp['passThroughNames'];assert nms==retained+mp['basisNames']
    ok=all(rec['actualMorphAttributes'][attr][nms.index(n)]==sr['actualMorphAttributes'][attr][names.index(n)]for n in retained for attr in ('position','normal'))
    rr=ca['roles'][role][arm];basisok=all(rec['actualMorphAttributes'][attr][nms.index(n)]['sha256']==rr[key][j]for attr,key in [('position','actualAllBasisPReadbackHashes'),('normal','actualAllBasisNReadbackHashes')]for j,n in enumerate(mp['basisNames']))
   meta[arm]={'actualNativeSceneAttrsIndexSkinClipExact':exactScene,'actualStockNativeRetainedMorphPAndNExact':ok,'actualStockNativeBasisPAndNBytesExact':basisok,'actualLoadedMorphNames':nms,'actualLoadedNativeSkinWeightsSHA256':r['actualLoadedWeightSHA256'][role+'-'+arm]}
  cases=[]
  for case in c['cases']:
   v={};fd={}
   for arm,m in models.items():
    rr,a=load_capture(rdir,r,role,arm,case);fd[arm]=a;ap=mapped(case,maps[arm]);assert rr['actualAppliedMorphs']==ap
    # Same exact camera recorded and source semantic case.
    assert rr['actualCamera']==next(x['actualCamera']for x in r['records']if x['id']==role+'-source-'+case['id'])
    pp=m.parts(clip=case['clip'],time=case['time'],morphs=ap);assert len(pp)==1 and np.array_equal(pp[0].triangles,z['rawI']);raw=pp[0].points;P=raw[z['first']];dup=float(np.linalg.norm(raw-P[z['inv']],axis=1).max());N=normals(m,z,ap,case);n0,ok=normrows(N);assert np.isfinite(raw).all()
    err=metric(np.linalg.norm(raw-a['world'].astype(float),axis=1)*1000)
    pairs,dg,area=identities(P,z['F'],th['twiceAreaDegenerateM2']);arr=pairarr(pairs);deg=np.asarray(sorted(dg),'<i8')
    f=out/f'{role}-{arm}-{case["id"]}.npz';np.savez_compressed(f,worldRaw=raw,worldPhysical=P,normalRaw=n0,normalValid=ok,strictPairs=arr,degenerateFaces=deg)
    v[arm]={'raw':raw,'P':P,'N':N,'pairs':pairs,'dg':dg,'data':{'actualAppliedMorphs':ap,'actualRawWorldSHA256':digest(raw.astype('<f8')),'actualPhysicalWorldSHA256':digest(P.astype('<f8')),'actualNormalSHA256':digest(n0.astype('<f8')),'actualSourcePhysicalDuplicatePoseMaxM':dup,'actualDirectVsStockWorldErrorMm':err,'actualStrictOriginalFacePairCount':len(pairs),'actualStrictOriginalFacePairSHA256':digest(arr),'actualDegenerateCount':len(dg),'actualDegenerateFaceSHA256':digest(deg),'actualMinTwiceAreaM2':area,'actualNativePosePrivateEvidenceSHA256':S(f),'actualAppliedControlMapMatchesStock':True}}
   b=v['source'];row={}
   for arm,x in v.items():
    f=x['data'];f.update(actualRawWorldErrorMm=metric(np.linalg.norm(x['raw']-b['raw'],axis=1)*1000),actualPhysicalWorldErrorMm=metric(np.linalg.norm(x['P']-b['P'],axis=1)*1000),actualFullPosedCornerNormalAngleDeg=angular(b['N'],x['N']),actualNewSourceRelativeStrictPairCount=len(x['pairs']-b['pairs']),actualLostSourceRelativeStrictPairCount=len(b['pairs']-x['pairs']),actualFirstNewOriginalFacePairs=sorted(x['pairs']-b['pairs'])[:32],actualNewSourceRelativeDegenerateCount=len(x['dg']-b['dg']),actualFirstNewDegenerateFaceIDs=sorted(x['dg']-b['dg'])[:32],actualImage=imetrics(fd['source'],fd[arm]));row[arm]=f
   print(role,case['id'],[(arm,round(row[arm]['actualRawWorldErrorMm']['RMS'],4),row[arm]['actualNewSourceRelativeStrictPairCount'])for arm in ('A','B')],flush=True)
   cases.append({'case':case,'arms':row})
  output[role]={'actualSceneAndNativeMorphReadback':meta,'knownSourceAll40EndpointRows':ends,'actualHeldCases':cases,'actualStorage':ca['roles'][role],'actualDistinctOriginalNativeGeometryCount':len({x['arms']['source']['actualPhysicalWorldSHA256']for x in cases})}
 gates={}
 def normals_ok(z,p95,ma):return z['invalidSourceRows']==z['invalidCandidateRows']==0 and z['P95'] is not None and z['P95']<=p95 and z['max']<=ma
 for arm in ('A','B'):
  ep=[x for z in output.values()for x in z['knownSourceAll40EndpointRows'][arm]];po=[x['arms'][arm]for z in output.values()for x in z['actualHeldCases']];so=[x['arms']['source']for z in output.values()for x in z['actualHeldCases']];sto=[z['actualStorage'][arm]for z in output.values()]
  checks={'G1_exact_source_except_selected_basis_and_map':all(x['actualAllNonselectedOriginalViewsByteExact']and x['actualAllRetainedAccessorDescriptorsDecodedExact']and x['actualOtherSourceJSONRestoredExactly']and x['actualNonselectedMorphCount']==58 and x['actualNativeBasisCount']==10 and x['actualCandidateNativeMorphCount']==68 for x in sto),
          'G2_actual_stock_native_schema_basis_map_world_parity':all(all(z['actualSceneAndNativeMorphReadback'][a][k]for k in ('actualNativeSceneAttrsIndexSkinClipExact','actualStockNativeRetainedMorphPAndNExact','actualStockNativeBasisPAndNBytesExact'))for z in output.values()for a in ('source',arm)) and all(x['actualAppliedControlMapMatchesStock'] and x['actualDirectVsStockWorldErrorMm']['max']<=th['sourceVsStockDirectMaxMm']and x['actualSourcePhysicalDuplicatePoseMaxM']<=th['duplicatePoseMaxM'] for x in po+so),
          'G3_all_known_active_P_error_and_inactive_leakage':all(x['activePhysicalPErrorMm']['RMS']<=th['activePhysicalPRMSMm'] and x['activePhysicalPErrorMm']['P95']<=th['activePhysicalPP95Mm'] and x['inactiveCandidatePAmplitudeMm']['max']<=th['inactiveCandidatePMaxMm']and x['actualCandidateSourcePDeltaPhysicalDuplicateMaxM']<=th['duplicatePoseMaxM']for x in ep),
          'G4_all_known_active_and_held_morphed_corner_normal':all(normals_ok(x['actualActiveCornerNormalAngleDeg'],th['activeCornerNormalP95Deg'],th['activeCornerNormalMaxDeg'])for x in ep)and all(normals_ok(x['actualFullPosedCornerNormalAngleDeg'],th['poseNormalP95Deg'],th['poseNormalMaxDeg'])for x in po),
          'G5_held_world_and_no_new_native_proper_contact_degen':all(all(x[k]['RMS']<=th['worldRMSMm']and x[k]['P95']<=th['worldP95Mm']and x[k]['max']<=th['worldMaxMm']for k in ('actualRawWorldErrorMm','actualPhysicalWorldErrorMm'))and x['actualNewSourceRelativeStrictPairCount']<=th['newStrictPairs']and x['actualNewSourceRelativeDegenerateCount']<=th['newDegenerateFaces']for x in po),
          'G6_actual_stock_visible_mask_and_color':all(x['actualImage']['actualMaskIoU']>=th['minimumMaskIoU']and x['actualImage']['actualCommonRGBMAE255']<=th['maximumCommonRGBMAE255']for x in po),
          'G7_actual_whole_file_including_map_savings':all(x['actualCombinedBytesSaved']>0 and x['actualNativeBasisCount']==c['rank']and x['actualF32MapLogicalBytes']==40*c['rank']*4 for x in sto)}
  gates[arm]={'gates':checks,'strictPass':all(checks.values()),'macroControlRelativeActivePRMS':float(np.mean([x['activeRelativePhysicalPRMS']for x in ep])),'macroControlAbsoluteActivePRMSMm':float(np.mean([x['activePhysicalPErrorMm']['RMS']for x in ep])),'worstKeyRelativeActivePRMS':max(x['activeRelativePhysicalPRMS']for x in ep),'worstKeyAbsoluteActivePRMSMm':max(x['activePhysicalPErrorMm']['RMS']for x in ep),'worstInactiveCandidatePAmplitudeMm':max(x['inactiveCandidatePAmplitudeMm']['max']for x in ep),'actualKnownKeyRows':len(ep),'actualNewStrictPairOccurrences':sum(x['actualNewSourceRelativeStrictPairCount']for x in po),'actualNewDegenerateOccurrences':sum(x['actualNewSourceRelativeDegenerateCount']for x in po),'actualHeldWorstWorldRMSMm':max(x['actualRawWorldErrorMm']['RMS']for x in po),'actualHeldMinimumMaskIoU':min(x['actualImage']['actualMaskIoU']for x in po),'actualHeldMaximumCommonRGBMAE255':max(x['actualImage']['actualCommonRGBMAE255']for x in po)}
 A,B=gates['A'],gates['B'];gain=1-B['macroControlRelativeActivePRMS']/A['macroControlRelativeActivePRMS']
 comparison={'macro_relative_active_RMS_gain_at_least10percent':gain>=th['minimumRelativeActiveRMSGain'],'macro_absolute_active_RMS_noninferior':B['macroControlAbsoluteActivePRMSMm']<=A['macroControlAbsoluteActivePRMSMm']*th['macroAbsoluteActiveRMSNoninferiorityRatio'],'worst_relative_key_noninferior':B['worstKeyRelativeActivePRMS']<=A['worstKeyRelativeActivePRMS']*th['worstKeyRelativeActiveRMSNoninferiorityRatio'],'no_more_new_strict_occurrences':B['actualNewStrictPairOccurrences']<=A['actualNewStrictPairOccurrences']}
 dump(D/'result.json',{'scope':'Actual native source-known40 morph dictionary lossy rank10 direct source approximation. No unseen shape inversion. Original source all40 known to basis; held poses/combinations/cameras excluded from basis; source actual rig diagnostic clips, not captured motion; all58 nonselected and other asset data retained, actual map required. Original editable native asset unchanged. No GPU/default.','preregSHA256':S(D/'prereg.sha256'),'candidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'sourceQualificationSHA256':S(D/'qualification.json'),'heldStockReceiptSHA256':S(rdir/'receipt.json'),'roles':output,'arms':gates,'comparativeB':comparison,'actualMacroRelativeGainB':gain,'evaluationWallSeconds':time.perf_counter()-t})
 print(gates,comparison,flush=True)
