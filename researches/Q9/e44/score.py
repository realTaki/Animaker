"""Final fixed primary gates; source actual dense sampled labels already frozen, no scheduling or fitting."""
from source import *
def J(p):return json.load(open(D/p))
if __name__=='__main__':
    for f in ['prereg.sha256','selection-freeze.sha256']:
        for l in (D/f).read_text().splitlines():
            h,p=l.split(maxsplit=1);assert S(D/p)==h
    c=cfg();s=J('selected-times.json');g=J('geometry-result.json');q=J('qualification.json')
    assert g['actualSelectedTimesSHA256']==S(D/'selected-times.json')and g['actualSelectionFreezeSHA256']==S(D/'selection-freeze.sha256')and g['actualPreregSHA256']==S(D/'prereg.sha256')
    for name,v in g['actualPrivateWitnessSHA256'].items():assert S(D/'private-strict'/name)==v
    allscope=True;rows={};cost={'A':{'wallSeconds':0.,'cpuSeconds':0.},'B':{'wallSeconds':s['actualProxyInitialization']['wallSeconds'],'cpuSeconds':s['actualProxyInitialization']['cpuSeconds']}}
    for k in c['clips']:
      x=s['clips'][k];y=g['clips'][k];a=y['scores']['A'];b=y['scores']['B'];ref=y['actualReferenceRows']
      odd=[r for r in ref if r['nativeLatticeIndex']%2];er=x['actualProxyEvenPoseRows']
      assert len(odd)==32 and len(er)==33 and [r['nativeLatticeIndex']for r in er]==list(range(0,65,2))
      assert all(r['sourceGeometrySHA256']==er[i//2]['actualSourceWorldGeometrySHA256']for i,r in enumerate(ref)if i%2==0)
      for row in er:
         f=D/'private-proxy'/f'{k}-{row["nativeLatticeIndex"]:02}.npy';assert S(f)==row['actualProxyPrivateFileSHA256']
      assert len(ref)==65 and all(len(x[a0])==len(set(x[a0]))==9 and set(c['sharedMandatoryScheduleIndices'])<=set(x[a0]) and all(i%2==0 for i in x[a0]) and y['actualOnlineScheduleTimings'][a0]['actualExactStrictCalls']==9 for a0 in ('A','B'))
      for a0 in ('A','B'):
        v=y['actualOnlineScheduleTimings'][a0];assert [r['nativeLatticeIndex']for r in v['actualRows']]==x[a0]
        for rr in v['actualRows']:
           assert rr['actualPairIDsSHA256']==ref[rr['nativeLatticeIndex']]['actualPairIDsSHA256']
      a0=y['actualOnlineScheduleTimings']['A'];b0=y['actualOnlineScheduleTimings']['B'];sc=x['actualSelectionTiming']
      tA={'wallSeconds':sc['actualUniformSelectionWallSeconds']+a0['actualScheduleNativeReadAndStrictWallSeconds'],'cpuSeconds':sc['actualUniformSelectionCPUSeconds']+a0['actualScheduleNativeReadAndStrictCPUSeconds']}
      tB={'wallSeconds':sc['actualBFullEvenPoseProxyAndSelectionWallSeconds']+b0['actualScheduleNativeReadAndStrictWallSeconds'],'cpuSeconds':sc['actualBFullEvenPoseProxyAndSelectionCPUSeconds']+b0['actualScheduleNativeReadAndStrictCPUSeconds']}
      for a1,t in [('A',tA),('B',tB)]:
        for field,v0 in t.items():cost[a1][field]+=v0
      rows[k]={'actualSchedules':{'A':x['A'],'B':x['B']},'actualProxyCoveredPhysicalPairs':{'A':x['actualACoveredProxyPhysicalVertexPairCount'],'B':x['actualBCoveredProxyPhysicalVertexPairCount']},'actualDenseOriginalDistinctGeometryHashes':y['actualDistinctDenseSourceGeometryHashes'],'actualOddDistinctGeometryHashes':y['actualDistinctHiddenOddGeometryHashes'],'actualNativeReferencePersistentInitialPairCount':y['actualDenseAllStatePersistentPairCount'],'actualT0StrictInheritedPairCount':y['actualDenseInheritedT0PairCount'],'scores':y['scores'],'actualMeasuredPerClipOnlinePlusProxyExcludingSharedBProxyInitialization':{'A':tA,'B':tB},'actualNewDenseReferenceExactCalls':y['actualReferenceNewStrictCalls'],'actualReuseDenseReferenceExactCalls':y['actualReferenceReusedStrictCalls']}
    nonempty=all(x['scores']['A']['actualOddHeldNovelUniqueOriginalFacePairs']>0 and x['scores']['A']['actualHiddenNovelEventRecall']['targetCount']>0 for x in rows.values())
    for k,x in rows.items():
      a=x['scores']['A'];b=x['scores']['B'];assert a['actualOddHeldNovelUniqueOriginalFacePairs']==b['actualOddHeldNovelUniqueOriginalFacePairs'] and a['actualHiddenNovelEventRecall']['targetCount']==b['actualHiddenNovelEventRecall']['targetCount']
    pairg=[x['scores']['B']['actualHiddenNovelUniquePairRecall']-x['scores']['A']['actualHiddenNovelUniquePairRecall']for x in rows.values()]if nonempty else []
    evg=[x['scores']['B']['actualHiddenNovelEventRecall']['recall']-x['scores']['A']['actualHiddenNovelEventRecall']['recall']for x in rows.values()]if nonempty else []
    short=all(x['scores']['A']['actualHiddenNovelShortEventRecall']['targetCount']==0 or x['scores']['B']['actualHiddenNovelShortEventRecall']['recall']>=x['scores']['A']['actualHiddenNovelShortEventRecall']['recall']for x in rows.values())
    ratio={k:cost['B'][k]/cost['A'][k]for k in cost['A']}
    gates={'G1 actual source/region/native IDs, same fixed9 even strict sample calls per arm and hidden odd32 no proxy, verified strict replay IDs':allscope,'G2 actual nonzero novel pair and event hidden denominator for both actual clips':nonempty,'G3 B odd-holdout novel unique pair recall noninferior each clip and macro gain >=.10':nonempty and min(pairg)>=0 and np.mean(pairg)>=c['gates']['minimumNovelPairRecallGainMacro'],'G4 B hidden temporal novel event recall noninferior each clip, macro gain>=.10, noninferior novel short events where qualified':nonempty and min(evg)>=0 and np.mean(evg)>=c['gates']['minimumNovelEventRecallGainMacro']and short,'G5 measured total B proxy initialization+33*2 native proxy poses+selected strict schedules, wall and CPU <=1.5 A':all(v<=c['gates']['maxTotalTimeRatio']for v in ratio.values())}
    gates={k:bool(v)for k,v in gates.items()}
    result={'scope':'Actual CC0 original native source motion QA only. No geometry, animation or other role edits. Original stable face IDs, fixed region vs full original context. Equal nine independently evaluated exact strict calls per schedule; B additional true known source even-lattice pose proxy and initialization cost included. Dense sampled reference65 (odd32 hidden from selection, not necessarily independent geometries given real symmetric curves). Event coverage defined over successive sampled strict labels, not continuous collision detector. Existing source inherent contact and strict tangency/coplanarity limits.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualSelectedTimesSHA256':S(D/'selected-times.json'),'actualSelectionFreezeSHA256':S(D/'selection-freeze.sha256'),'actualGeometryResultSHA256':S(D/'geometry-result.json'),'actualOriginalSourceSHA256':EXPECT['native'],'clips':rows,'actualMacroUniqueNovelPairRecallGain':float(np.mean(pairg))if pairg else None,'actualMacroNovelEventRecallGain':float(np.mean(evg))if evg else None,'actualNovelShortEventNoninferiority':short,'actualMeasuredTotalOnlinePlusProxyIncludingBExtraInitialization':cost,'actualTotalWallAndCPURatiosBOverA':ratio,'actualDenseReferenceCompletionCostsSeparate':{k:{'wallSeconds':v['actualReferenceCompletionWallSeconds'],'cpuSeconds':v['actualReferenceCompletionCPUSeconds']}for k,v in g['clips'].items()},'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
    (D/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('actual result',json.dumps(result,indent=2))
