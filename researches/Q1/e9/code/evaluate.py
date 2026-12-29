"""After blind freeze reveal original source signs and actual native source P; new true-camera held and physical gate."""
from model import *
from base.qa.strict_crossing_gate import exact,cross_exact
m=Native();start=time.perf_counter();fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text());tr=json.loads((D/'truth-private/source-lock.json').read_text())
assert fr['protocolSHA']==sha(D/'protocol.md')==ob['protocolSHA'] and fr['observationLockSHA']==sha(D/'observations/observation-lock.json')and ob['privateSourceLockSHA']==sha(D/'truth-private/source-lock.json')
assert not(D/'results/evaluation.json').exists()
f=D/'truth-private/source-ring-P.npy';assert sha(f)==tr['actualSourceRingPSHA'];P=np.load(f);assert np.array_equal(P,m.sourceRing[0])
true_side=tr['actualNativeRingSide'];assert np.all(np.sign(P[:,0])==true_side)
assert np.array_equal(m.candidate_ring(true_side)[0],m.sourceRing[0]) and np.array_equal(m.candidate_ring(true_side)[1],m.sourceRing[1]) and np.array_equal(m.candidate_ring(true_side)[2],m.sourceRing[2])
baseP,baseF,baseUV,baseMat,baseOwner=m.legBase
def physical(r):
 p,i,u=r;v=p[i];bad=set(np.flatnonzero(np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)<1e-12).tolist())
 ss=set(map(tuple,exact(p,i,np.ones(len(i),bool)).tolist()));cross=set(map(tuple,cross_exact(p,i,baseP,baseF).tolist()))
 return ss,cross,bad
ssp,scp,bap=physical(m.sourceRing);nativePhys={'actualSourceRingSelfStrict':len(ssp),'actualSourceRingVsContextStrict':len(scp),'actualSourceRingDegenerates':len(bap),'actualOriginalLegContextTriangles':len(baseF)}
sides=sorted({z['decidedSide']for r in fr['cases'].values()if r['localQualified']for z in r['arms'].values()if z['decidedSide']is not None})
Pheld=D/'results/held';Pheld.mkdir(exist_ok=True)
phys={};held={};heldpan=[]
for s in sides:
 r=m.candidate_ring(s);q,i,u=r;ss,sc,ba=(ssp,scp,bap)if all(np.array_equal(a,b)for a,b in zip(r,m.sourceRing))else physical(r)
 d=np.linalg.norm(q-P,axis=1)*1000
 phys[s]={'nativeRingRMSMM':float(np.sqrt(np.mean(d*d))),'nativeRingMaxMM':float(d.max()),'actualRingPSameSourceExact':bool(np.array_equal(q,P)),'actualSameSourceRestoredIUV':bool(np.array_equal(i,m.sourceRing[1])and np.array_equal(u,m.sourceRing[2])),'actualUnorderedTriangleIdentityExact':bool(np.array_equal(np.sort(i,axis=1),np.sort(m.sourceRing[1],axis=1))),'actualOutsideAccessoryExact':all(np.array_equal(a,b)for a,b in zip(tuple(x[:len(baseP)]if j==0 else x[:len(baseF)]for j,x in enumerate(m.leg(r))),m.legBase)),'actualRingSelfStrict':len(ss),'actualRingVsContextStrict':len(sc),'actualRingDegenerates':len(ba),'newSelfPairIDs':sorted(ss-ssp),'newCrossPairIDs':sorted(sc-scp),'newDegenerateIDs':sorted(ba-bap),'removedSelfPairs':len(ssp-ss),'removedCrossPairs':len(scp-sc)}
 held[s]={}
for y in HELD:
 src,own=m.render(m.leg(),y,'leg',True);f=Pheld/f'source-{y:+d}.png';h=save_rgb(f,src);pics=[src]
 for s in sides:
  im,oi=m.render(m.leg(m.candidate_ring(s)),y,'leg',True);f1=Pheld/f'side-{s:+d}-{y:+d}.png';v=local_score(src,im)
  held[s][str(y)]={'actualSourceRGBSHA':h,'actualCandidateRGBSHA':save_rgb(f1,im),'actualSourceRingVisiblePixels':int((own==1).sum()),'actualPredictedRingVisiblePixels':int((oi==1).sum()),'actualRGBExact':bool(np.array_equal(src,im)),**v};pics.append(im)
 heldpan.append((f'{y:+d}° actual true camera; same shared author ring target',pics))
# Source sign reveal after freeze, actual source observation replay & selected RGB comparison
rows={};pan=[]
for cid,c in fr['cases'].items():
 t=tr['sourceCases'][cid]
 if not c['localQualified']:rows[cid]={'localQualified':False,'sourceTruthQualification':t};continue
 srcL=np.asarray(Image.open(D/'observations'/ob['cases'][cid]['legRGBFile']).convert('RGB'));srcH=np.asarray(Image.open(D/'observations'/ob['cases'][cid]['headRGBFile']).convert('RGB'))
 assert np.array_equal(srcL,m.render(m.leg(),t['trueSignedYaw'],'leg'))and np.array_equal(srcH,m.render(m.head,t['trueSignedYaw'],'head'))
 rr={'localQualified':True,'anchorQualified':c['anchorQualified'],'BAnchorFallback':c['BAnchorFallback'],'actualSourceTruth':t,'arms':{}}
 pics=[srcL];pins=srcH.copy();pins[pin(srcH)]=[50,220,210]
 for a,z in c['arms'].items():
  side=z['decidedSide'];yaw=z['decidedSignedYaw'];r={'decidedSide':side,'decidedSignedYaw':yaw,'actualCorrectSide':side==true_side,'actualCorrectSignedYaw':yaw==t['trueSignedYaw'],'exactTieHypotheses':z['exactTieHypotheses'],'nearHypotheses':z['actualNearHypotheses'],'nearSideAmbiguous':z['actualNearSideAmbiguous'],'nearYawAmbiguous':z['actualNearYawAmbiguous'],'nearInconsistent':z['actualNearInconsistent'],'runnerUpMargin':z['runnerUpMargin'],'bestLoss':z['bestLoss']}
  if side is not None:
   f=D/f'results/{cid}-{a}-ring-P.npy';assert sha(f)==z['actualFrozenRingPSHA']and np.array_equal(np.load(f),m.candidate_ring(side)[0])
   z0=phys[side];zz=list(held[side].values());r['nativeRingRMSMM']=z0['nativeRingRMSMM'];r['nativeRingMaxMM']=z0['nativeRingMaxMM'];r['heldMeanLocalLoss']=float(np.mean([x['localLoss']for x in zz]));r['heldMeanForegroundIoU']=float(np.mean([x['foregroundIoU']for x in zz]));r['newStrictPairOccurrences']=len(z0['newSelfPairIDs'])+len(z0['newCrossPairIDs']);r['newDegenerateOccurrences']=len(z0['newDegenerateIDs']);r['nativeOutsideExact']=z0['actualOutsideAccessoryExact'];r['actualSameSourceRestoredIUV']=z0['actualSameSourceRestoredIUV']
  else:r.update(nativeRingRMSMM=None,nativeRingMaxMM=None,heldMeanLocalLoss=None,heldMeanForegroundIoU=None,newStrictPairOccurrences=None,newDegenerateOccurrences=None,nativeOutsideExact=None,actualSameSourceRestoredIUV=None)
  r['gates']={'correctCameraAndSide':r['actualCorrectSide']and r['actualCorrectSignedYaw'],'nativePlacement':side is not None and r['nativeRingRMSMM']<=.1 and r['actualSameSourceRestoredIUV'],'heldLocal':side is not None and r['heldMeanLocalLoss']<=.01 and r['heldMeanForegroundIoU']>=.98,'sourceRelativePhysicalAndOutsideExact':side is not None and r['newStrictPairOccurrences']==0 and r['newDegenerateOccurrences']==0 and r['nativeOutsideExact']};r['pass']=all(r['gates'].values())
  if side is not None and yaw is not None:pics.append(m.render(m.leg(m.candidate_ring(side)),yaw,'leg'))
  else:pics.append(np.full_like(srcL,240))
  rr['arms'][a]=r
 pics.extend([srcH,pins]);pan.append((f'{cid} true yaw {t["trueSignedYaw"]:+d}° source {"anchor supported"if c["anchorQualified"]else "anchor abstain / local fallback"}',pics))
 rows[cid]=rr;print(cid,t['trueSignedYaw'],c['anchorQualified'],{a:{'side/yaw':[z['decidedSide'],z['decidedSignedYaw']],'margin':z['runnerUpMargin'],'near':z['nearHypotheses'],'pass':z['pass']}for a,z in rr['arms'].items()},flush=True)
local=[r for r in rows.values()if r['localQualified']];eligible=[r for r in local if r['anchorQualified']];agg={}
for a in 'AB':
 rs=[r['arms'][a]for r in eligible];r0=[r['arms'][a]for r in local];amb=lambda q:q['nearSideAmbiguous']or q['nearYawAmbiguous']or q['nearInconsistent']or len(q['exactTieHypotheses'])>1
 agg[a]={'allLocalCases':len(local),'allLocalCasesPassing':sum(q['pass']for q in r0),'anchorEligibleCases':len(eligible),'anchorEligiblePassing':sum(q['pass']for q in rs),'anchorEligibleCorrectJoint':sum(q['actualCorrectSide']and q['actualCorrectSignedYaw']for q in rs),'anchorEligibleExactOrNearAmbiguous':sum(amb(q)for q in rs),'anchorEligibleMeanNearCount':float(np.mean([len(q['nearHypotheses'])for q in rs])),'anchorEligibleMeanMargin':float(np.mean([q['runnerUpMargin']for q in rs]))}
def amb(q):return q['nearSideAmbiguous']or q['nearYawAmbiguous']or q['nearInconsistent']or len(q['exactTieHypotheses'])>1
benefits=[k for k,r in rows.items()if r['localQualified']and r['anchorQualified']and (not r['arms']['A']['actualCorrectSide']or not r['arms']['A']['actualCorrectSignedYaw']or amb(r['arms']['A']))and r['arms']['B']['pass']and not amb(r['arms']['B'])]
gates={'BAnchorEligiblePassCountNoninferior':agg['B']['anchorEligiblePassing']>=agg['A']['anchorEligiblePassing'],'BNoPerCaseHarm':all(not r['arms']['A']['pass']or r['arms']['B']['pass']for r in eligible),'BIncrementalTrueResolution':bool(benefits)}
boards={'train':board(pan,['actual local source','A local selected','B anchor selected','actual head source','actual RGB pin cue'],'Actual natural opposite views: blind camera sign + ring side',D/'actual-sign-decision-board.jpg',cell=182),'held':board(heldpan,['actual source']+[f'selected side {s:+d}'for s in sides],'Actual new held viewpoints: shared native ring-placement target',D/'actual-held-placement-board.jpg',cell=230)}
out={'protocolSHA':sha(D/'protocol.md'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualPrivateSourceLockSHA':sha(D/'truth-private/source-lock.json'),'actualPhysicalSource':nativePhys,'actualSelectedSidePhysical':phys,'actualSharedHeldBySide':held,'actualCases':rows,'aggregate':agg,'gates':gates,'incrementalBenefitActualCases':benefits,'actualUniqueHeldViews':list(HELD),'actualHeldOriginalRingSharedAcrossCases':True,'actualEvaluationSeconds':time.perf_counter()-start,'actualBoardSHA':boards,'scope':'One original naturally asymmetric native source, known exact local candidate template, sign and side retrieval from genuine original camera views. No reflected target or arbitrary mirror correction; no animation/export/engine.'}
save_json(D/'results/evaluation.json',out);print('FINAL',sha(D/'results/evaluation.json'),json.dumps(agg,indent=2),gates,flush=True)
