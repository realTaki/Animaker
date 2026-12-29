from source import *
from build import lock
import math
C=cfg();G=J(D/'gates.json')
if __name__=='__main__':
 for n in ('prereg.sha256','selection-freeze.sha256','candidate-freeze.sha256'):lock(n)
 e=J(D/'native-evaluation.json');b=J(D/'held-render/receipt.json');dr=J(D/'reduction-receipt.json');cr=J(D/'candidate-receipt.json')
 assert e['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')
 R0={x['id']:x for x in b['records']};assert len(R0)==30 and set(R0)==set(b['actualFrameNPZSHA256'])
 source,m0=source();arms={'T':source,'A':PosedGLB(D/'candidates/A.glb'),'B':PosedGLB(D/'candidates/B.glb')};maps={a:np.load(D/'private-lineage'/f'{a}.npz')for a in 'AB'}
 rc=J(D/'render-config.json');assert len(rc['cases'])==len(e['rows'])==10
 for a,g in arms.items():
  meta=b['roles']['Willow-'+a];assert meta['actualNativeMeshCount']==215 and meta['actualOpaqueStockMaterials']
  nd={z['nodeID']:z for z in meta['actualLoadedIndexHashes']}
  for n,pi,name,p in g.surfaces():
   src=raw(g,p['indices']);assert H(src.tobytes())==nd[n]['sha256']
  assert b['inputSHA256']['Willow-'+a]==(EXPECT if a=='T'else cr['roles'][a]['actualCandidateGLBSHA256'])
 metaT=b['roles']['Willow-T'];ids=[x[0]for x in metaT['actualNativeNodes']]
 # Candidate only selected node raw vertex/triangle count, original other owner mesh IDs,
 # morph count/skin matrices/bone bindings/material flags/clip names exact.
 def meta_proof(a):
  x=b['roles']['Willow-'+a];n0={n[0]:n for n in metaT['actualNativeNodes']};n1={n[0]:n for n in x['actualNativeNodes']};k=C['sourceNodeID']
  assert set(n0)==set(n1) and all(n0[i]==n1[i]for i in n0 if i!=k)
  assert n1[k][2]==len(maps[a]['used'])and n1[k][3]==C['targetTriangles']and n1[k][4]==n0[k][4]==4
  skip={'actualNativeV','actualNativeT','actualNativeNodes','actualNativeIndexArrays','actualNativeTotalIndexBytes','actualLoadedIndexHashes','actualQualityParseMilliseconds'}
  return {k:v for k,v in x.items()if k not in skip}=={k:v for k,v in metaT.items()if k not in skip}
 metaeq={a:meta_proof(a)for a in 'AB'}
 def split(a,world):
  z=b['roles']['Willow-'+a]['actualNativeNodes'];p0=0;o={}
  for i,name,count,t,nm in z:o[i]=world[p0:p0+count];p0+=count
  assert p0==len(world);return o
 fits=[];O=D/'private-evaluation'
 for row,c in zip(e['rows'],rc['cases']):
  assert row['id']==c['id'];rowid=c['id'];arrays={};native={};stock0={}
  assert S(O/f'{rowid}-contacts.json')==row['actualPrivateOriginalCandidateContactsSHA256'] and S(O/f'{rowid}-visual.npz')==row['actualPrivateVisualSHA256']
  for a in arms:
   k=f'Willow-{a}-{rowid}';rr=R0[k];path=D/'held-render'/f'{k}.npz';assert S(path)==b['actualFrameNPZSHA256'][k] and rr['sourceCase']==c
   with np.load(path)as gg:world=gg['world'];img=gg['color']
   assert H(world.astype('<f4').tobytes())==rr['actualGBufferHashes']['world']and H(img[::-1].copy().tobytes())==rr['actualGBufferHashes']['color']
   ff=O/f'{rowid}-{a}-full.npy';v=row['actualDirectWorldRows'][a];assert S(ff)==v['privateSHA256'];dw=np.load(ff);assert digest(dw)==v['sha256'] and dw.shape==world.shape
   delta=float(np.linalg.norm(dw-world.astype(float),axis=1).max()*1000);native[a]=split(a,world);arrays[a]=img;stock0[a]={'frameID':k,'actualDirectWorldMaxMm':delta,'actualSourceCameraMorphDrawReadback':{k:rr[k]for k in ('actualCameraTarget','actualActiveMorphMeshes','actualExplicitMorphRowsApplied','actualRenderDrawCalls','actualRenderDrawTriangles')}}
  z={'actualCase':c,'actualSourceNonBackgroundPixels':int((np.abs(arrays['T'][:,:,:3].astype(int)-[247,244,238])>2).any(2).sum()),'arms':{}}
  for a in 'AB':
   S0=stock0['T']['actualSourceCameraMorphDrawReadback'];S1=stock0[a]['actualSourceCameraMorphDrawReadback'];assert S1['actualRenderDrawTriangles']==S0['actualRenderDrawTriangles']-6384
   i=C['sourceNodeID'];rawEq=np.array_equal(native['T'][i][maps[a]['used']],native[a][i]);other=all(np.array_equal(native['T'][k],native[a][k])for k in native['T']if k!=i)
   q=np.abs(arrays['T'].astype(int)-arrays[a].astype(int));z['arms'][a]={**stock0[a],'actualOrdinaryNativeSourceSurvivingHeadRowsExact':rawEq,'actualOrdinaryOtherOwnersAllWorldRowsExact':other,'actualSameNativeCameraMorphDrawCallCountExact':all(S0[k]==S1[k]for k in S0 if k!='actualRenderDrawTriangles'),'actualRGBAMAE255Descriptive':float(q.mean()),'actualRGBAChangedPixelsDescriptive':int(q.any(2).sum())}
  z['source']=stock0['T'];fits.append(z)
 rows=e['rows'];held=[v for v in rows if v['held']]
 assert len(held)==7 and len(rows)==10
 absolute={};report={}
 for a in 'AB':
  r=[x['arms'][a]for x in rows];h=[x['arms'][a]for x in held];rawbind=e['actualRawBindRelativeGeometry'][a]['actualRawBindSourceRelativeSymmetric'];activeOk=all(x['actualSourceActiveFaceCount']>=G['minHeldOriginalActiveFaces']for x in held)
  # No held active support omission allowed. If empty, report undefined aggregate and fail.
  H=[x['activeActualSourceToCandidate']for x in h];mean=float(np.mean([x['RMSmm']for x in H]))if all(x is not None for x in H)else None
  gates={
   'G1 exact native source protected rims/other owners/retained raw base+four PN morphs, matched 18000 and topology':dr['roles'][a]['actualTargetReached']and cr['roles'][a]['actualAllSelectedSurvivingOriginalNativeBaseAndFourPNMorphRowsBitExact']and cr['roles'][a]['actualOriginalAllOtherNativeDescriptorsExact']and all(x['actualNativeRetainedAllRowsExact']and x['actualOriginalOtherNativeOwnersPIExact']and x['actualSelectedTopology']['boundary']==344 and x['actualSelectedTopology']['Euler']==-2 and x['actualSelectedTopology']['components']==1 and x['actualSelectedTopology']['nonmanifold']==x['actualSelectedTopology']['sameDirected']==x['actualSelectedTopology']['duplicateTriangles']==0 for x in r),
   'G2 actual raw bind RMS <=.75, all native RMS <=1 and max sample <=4mm; every held active support and directed RMS <=1/P95 <=2mm':rawbind['RMSmm']<=G['restWholeRMSMaxMm']and all(x['wholeSurfaceSymmetric']['RMSmm']<=G['heldWholeRMSMaxMm']and x['wholeSurfaceSymmetric']['maxSampleMm']<=G['heldWholeMaxSampleMm']for x in r)and activeOk and all(x is not None and x['RMSmm']<=G['heldActiveDirectedRMSMaxMm']and x['P95mm']<=G['heldActiveDirectedP95MaxMm']for x in H),
   'G3 isolated true same-view head masks all min IoU >=.99':all(x['minActualSourceIsolatedMaskIoU']>=G['isolatedMaskIoUMin']for x in r),
   'G4 actual original source owner proper nonincrease, zero unsupported and unresolved ambiguous modified-facet contacts, no new selected degenerates':all(x['actualAllOwnerCountNonincrease']and x['actualUnsupportedNewPairs']==0 and x['actualUnresolvedAmbiguousPairs']==0 and x['actualSelectedTopology']['degenerate']<=rr['actualSourceTopology']['degenerate']for x,rr in zip(r,rows)),
   'G5 actual ordinary stock full original survivor/context world, same native camera/morph/draw calls and direct-stock <=.05mm':metaeq[a]and all(x['arms'][a]['actualOrdinaryNativeSourceSurvivingHeadRowsExact']and x['arms'][a]['actualOrdinaryOtherOwnersAllWorldRowsExact']and x['arms'][a]['actualSameNativeCameraMorphDrawCallCountExact']and x['source']['actualDirectWorldMaxMm']<=G['maxNativeDirectStockMm']and x['arms'][a]['actualDirectWorldMaxMm']<=G['maxNativeDirectStockMm']and x['actualSourceNonBackgroundPixels']>=G['minActualSourceNonBackgroundPixels']for x in fits)}
  gates={k:bool(v)for k,v in gates.items()};absolute[a]={'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictAbsolutePass':all(gates.values())}
  report[a]={'actualHeldActiveSourceDirectedMeanRMSmm':mean,'actualHeldFullSymmetricMeanRMSmm':float(np.mean([x['wholeSurfaceSymmetric']['RMSmm']for x in h])),'actualRawBindSymmetricRMSmm':rawbind['RMSmm'],'actualAllStateMinimumMaskIoU':min(x['minActualSourceIsolatedMaskIoU']for x in r),'actualAllStateUnresolvedAmbiguousPairOccurrences':sum(x['actualUnresolvedAmbiguousPairs']for x in r),'actualAllStateUnsupportedNewPairOccurrences':sum(x['actualUnsupportedNewPairs']for x in r),'actualAllStateSelectedProperPairOccurrences':sum(x['actualContactPairCount']for x in r),'actualAllStateExactUnchangedPairOccurrences':sum(x['actualExactUnchangedContactPairCount']for x in r)}
 A=report['A'];B=report['B'];ra=A['actualHeldActiveSourceDirectedMeanRMSmm'];rb=B['actualHeldActiveSourceDirectedMeanRMSmm']
 def cat_no_worse(v):
  a=v['arms']['A']['actualProperByOriginalOwner'];b=v['arms']['B']['actualProperByOriginalOwner'];return all(b.get(n,{}).get(k,0)<=a.get(n,{}).get(k,0)for n in set(a)|set(b)for k in ('candidateProperCount','ambiguousPossibleSourceSupport','unsupportedNew'))
 compare={
 'C1 held mean actual active directed RMS relative gain >=10% and absolute >=.05mm':ra is not None and rb is not None and rb<=ra*(1-G['minHeldRelativeActiveMeanRMSGain']) and ra-rb>=G['minHeldAbsoluteActiveMeanRMSGainMm'],
 'C2 raw and native neutral RMS noninferior <=.05mm':B['actualRawBindSymmetricRMSmm']<=A['actualRawBindSymmetricRMSmm']+G['maxRestRMSNoninferiorityMm']and rows[0]['arms']['B']['wholeSurfaceSymmetric']['RMSmm']<=rows[0]['arms']['A']['wholeSurfaceSymmetric']['RMSmm']+G['maxRestRMSNoninferiorityMm'],
 'C3 each held symmetric and active directed RMS noninferiority <=.10mm':all(x['arms']['B']['wholeSurfaceSymmetric']['RMSmm']<=x['arms']['A']['wholeSurfaceSymmetric']['RMSmm']+G['maxHeldRMSNoninferiorityMm']and x['arms']['A']['activeActualSourceToCandidate']is not None and x['arms']['B']['activeActualSourceToCandidate']is not None and x['arms']['B']['activeActualSourceToCandidate']['RMSmm']<=x['arms']['A']['activeActualSourceToCandidate']['RMSmm']+G['maxHeldRMSNoninferiorityMm']for x in held),
 'C4 no additional proper, unsupported, or unresolved ambiguous source contact per original owner/state':all(cat_no_worse(x)for x in rows)}
 compare={k:bool(v)for k,v in compare.items()}
 dump(D/'result.json',{'scope':'Genuine existing Willow known-source untextured head skin matched endpoint reduction; actual source author native rest/Joy/Blink dev and seven held shapes. Exact source aperture and original raw surviving attrs/4 morph P/N, context, rig; no future UV/texture, art, source clean, continuous/swept or production contact claim. Changed face possible lineage support counted ambiguous unresolved.','actualNativeEvaluationSHA256':S(D/'native-evaluation.json'),'actualStockCaptureSHA256':S(D/'held-render/receipt.json'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualPreregisSHA256':S(D/'prereg.sha256'),'actualRows':rows,'actualRawBindGeometry':e['actualRawBindRelativeGeometry'],'actualStockRows':fits,'absolute':absolute,'comparative':{'gates':compare,'passed':sum(compare.values()),'total':len(compare),'strictComparativePass':all(compare.values())},'arms':report,'actualOverallStrictBPass':absolute['B']['strictAbsolutePass']and all(compare.values()),'actualSourceRespectingSelectionWallSeconds':{a:dr['roles'][a]['actualReductionWallSeconds']for a in 'AB'},'actualNativeEvaluationWallSeconds':e['actualNativeEvaluationWallSeconds'],'actualStockCaptureWallSeconds':b['wallSeconds']})
 print('absolute',absolute,'comparative',compare,'actual',report,flush=True)
