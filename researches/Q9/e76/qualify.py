from source import *
import time
def meta_cases(m,C):
 d=m.doc;out=[]
 for c in C['development']+C['held']:
  z={'id':c['id'],'explicitMorphNames':list(c['morphs']),'heldMetadataOnly':c in C['held']}
  assert set(c['morphs'])<=set(m.morph_names(C['sourceNodeID'])) and all(0<=w<=1 for w in c['morphs'].values())
  if c['clip']:
   a=m.clip(c['clip']);l=m.clip_length(c['clip']);assert 0<c['time']<l
   ch=[x for x in a['channels']if x['target']['node']==C['sourceNodeID']];z.update(duration=l,headNativeTrackPaths=[x['target']['path']for x in ch])
   if not c['morphs']:assert any(x['target']['path']=='weights'for x in ch)
  out.append(z)
 return out
if __name__=='__main__':
 for n in ('qualification-lock.sha256','source-dependencies.sha256'):
  for l in (D/n).read_text().splitlines():
   h,p=l.split(maxsplit=1);assert S(D/p)==h
 t0=time.perf_counter();m,s=source();C=cfg();P=s['P'];F=s['F'];E=s['E'];L=s['locked'];g=C['guards'];qq=C['sourceQualification'];assert s['topo']['V']==12362 and s['topo']['T']==24384
 T=s['topo'];meta=meta_cases(m,C);free=(~L[E].any(1))&(s['edgeCounts']==2);dist=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1)*1000;wd=np.abs(s['W'][E[:,0]]-s['W'][E[:,1]]).sum(1);uv=np.linalg.norm(s['at']['TEXCOORD_0'][E[:,0]]-s['at']['TEXCOORD_0'][E[:,1]],axis=1);dm=np.linalg.norm(s['M'][:2,E[:,0]]-s['M'][:2,E[:,1]],axis=2).max(0)*1000
 legal=free&(dist<=g['maxRestEndpointDistanceMm'])&(wd<=g['maxWeightL1'])&(uv<=g['maxUVEndpointDistance'])&(dm<=g['maxTrainingMorphDeltaDifferenceMm'])
 need=(len(F)-C['targetTriangles'])//2;assert C['targetTriangles']%2==len(F)%2
 originalShapeMeta={}
 for i,n in enumerate(s['names']):
  q0=np.linalg.norm(s['M'][i],axis=1)*1000;originalShapeMeta[n]={'heldOriginalPeakSupportCoarseScoutKnown':i>=2,'actualOriginalUnprotectedRowsAbove1mm':int(((q0>1)&~L).sum()),'actualOriginalUnprotectedPeakMm':float(q0[~L].max()),'actualOriginalBasePlusAuthorPeakLocalMinimumAreaAndTopology':topo(P+s['M'][i],F)[0]}
 assert all(x['actualOriginalBasePlusAuthorPeakLocalMinimumAreaAndTopology']['degenerate']==0 for x in originalShapeMeta.values())
 O=D/'private-development';O.mkdir(exist_ok=False)
 rows=[];worlds=[];base=None
 for c0 in C['development']:
  h,parts=native(m,c0);assert np.array_equal(h.triangles,F) and len(parts)==215 and np.isfinite(h.points).all()
  x=h.points;worlds.append(x);p0=O/(c0['id']+'.npy');np.save(p0,x)
  if base is None:base=x
  dv=np.linalg.norm(x-base,axis=1)*1000;tt=topo(x,F)[0]
  p,tst,dt=contacts(x,F,parts,C['sourceName']);f=O/(c0['id']+'-proper.json');dump(f,p)
  row={'actualState':c0,'actualNativeOriginalWorldSHA256':digest(x),'actualPrivateWorldSHA256':S(p0),'actualPrivateOriginalContactIDsSHA256':S(f),'actualFullSourceNativeOwners':len(parts),'actualNativeSelectedTopology':tt,'actualUnprotectedVertexMotionAbove1mm':int(((dv>1)&~L).sum()),'actualUnprotectedMotionPeakMm':float(dv[~L].max()),'originalProperByOwner':{k:len(v)for k,v in p.items()},'actualTestedContextOwnerAndOriginalFaceCounts':tst,'actualContactWallSeconds':dt}
  rows.append(row);print(c0['id'],row['originalProperByOwner'],'context',len(tst),'contact seconds',dt,'active',row['actualUnprotectedVertexMotionAbove1mm'],row['actualUnprotectedMotionPeakMm'],flush=True)
 np.savez_compressed(D/'private-source-geometry.npz',P=P,F=F,lock=L,bd=s['bd'],dev=np.asarray(worlds),W=s['W'],UV=s['at']['TEXCOORD_0'],trainMorphP=s['M'][:2],sourcePhysicalID=np.arange(len(P)),sourceFaceID=np.arange(len(F)))
 gates={'G1 genuine original topology four true boundary loops, no degenerates/duplicates/nonmanifold, Euler-2':T['components']==1 and T['Euler']==-2 and T['boundary']==344 and T['nonmanifold']==T['sameDirected']==T['duplicateTriangles']==T['degenerate']==0,
 'G2 two-ring actual original aperture protection and all named author native attrs/targets present':s['lockCounts']==[344,688,1032] and len(s['names'])==4,
 'G3 genuine actual native Joy/Blink unprotected motion support every dev trained shape':all(x['actualUnprotectedVertexMotionAbove1mm']>=qq['minFreeActiveRowsEachTrain']and x['actualUnprotectedMotionPeakMm']>=qq['minFreePeakMmEachTrain']for x in rows[1:])and all(x['actualNativeSelectedTopology']['degenerate']==0 for x in rows),
 'G4 optimistic original eligible edge domain enough':int(legal.sum())>=qq['minInitialLegalEdgeNecessaryMultiplier']*need,
 'G5 actual original dev native self/context proper census bounded and full original source owner roster, held only metadata':all(x['actualContactWallSeconds']<=qq['maxDevelopmentNativeContactWallSecondsPerState']and x['actualFullSourceNativeOwners']==215 for x in rows)}
 gates={k:bool(v)for k,v in gates.items()}
 q={'scope':'Existing original author native head skin/actual dev source worlds proper contact IDs; source-only qualification, held metadata only, no candidate. Original held target peak coarse supports were already scouted and disclosed; no held actual pose, contact or camera acquired. Existing source inherited strict contacts are not clean/pass. Actual batched proper predicate from prior Q9/e66 equivalence, stable original head/context face IDs.','actualSourceSHA256':EXPECT,'actualSourceNode':C['sourceNodeID'],'actualOriginalTopology':T,'actualBoundaryLoops':[{'length':len(x),'meanSourceCoordinatesM':P[x].mean(0).tolist(),'extentM':np.ptp(P[x],axis=0).tolist(),'orderedOriginalRawIDSHA256':digest(np.asarray(x,'<i8'))}for x in s['loops']],'actualLockedCountsByRimAndTwoRings':s['lockCounts'],'actualAllCornerProtectedFaceCount':int(s['allCornerLockedFaces'].sum()),'actualAnyCornerProtectedFaceCount':int(s['anyCornerLockedFaces'].sum()),'actualOriginalNamedMorphSupportSummary':originalShapeMeta,'actualOriginalEligibleEdgesInitial':int(legal.sum()),'actualRequiredCollapseCount':need,'actualTheoreticalMinimumTrianglesIfAllUnlockedRemoved':int(len(F)-2*((~L).sum())),'actualSourceAttributeNames':list(s['at']),'actualOriginalSelectedAttrRawHashes':{k:digest(x)for k,x in s['at'].items()},'actualPrivateSourceGeometrySHA256':S(D/'private-source-geometry.npz'),'actualOriginalDevShapeDataRows':rows,'actualNativeHeldInputMetadata':meta,'actualNativeHeldPosedScenesAccessed':0,'qualificationGates':gates,'qualified':all(gates.values()),'actualSourceQualificationWallSeconds':time.perf_counter()-t0}
 dump(D/'qualification.json',q);print('source qualification',q['qualified'],gates,int(legal.sum()),q['actualSourceQualificationWallSeconds'],flush=True)
