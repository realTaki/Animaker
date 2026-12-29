"""Frozen exact native same-source contact sample assay; 9 online strict calls each, dense reference only after schedules freeze."""
from source import *
from strict_crossing_gate import exact
import time
def J(p):return json.load(open(D/p))
def rawset(v):return {tuple(map(int,x))for x in v}
def st(x):return {'count':len(x),'first':sorted(x)[:12]}
def call(source,z,clip,i):
    t=time.perf_counter();cpu=time.process_time()
    P,dup=state(source,z,clip,i/32);a=exact(P,z['F'],z['selected']);pairs=np.sort(z['sourceFaceIDs'][a],axis=1);pairs=np.asarray(sorted(rawset(pairs)),'<i8').reshape(-1,2)
    return pairs,{'sourceGeometrySHA256':digest(P.astype('<f8')),'actualRawDuplicatePoseMaxM':dup,'actualExactOriginalFacePairs':len(pairs),'actualPairIDsSHA256':digest(pairs),'wallSeconds':time.perf_counter()-t,'cpuSeconds':time.process_time()-cpu}
def event_roster(ref):
    spans={}
    for i,p in enumerate(ref):
       for x in p:spans.setdefault(x,[]).append(i)
    events=[]
    for k,v in sorted(spans.items()):
       t0=t1=v[0]
       for j in v[1:]:
          if j==t1+1:t1=j
          else:events.append((k,t0,t1));t0=t1=j
       events.append((k,t0,t1))
    return events
def events_metric(events,indices):
    ids=set(indices);ok=[(x,s,e)for x,s,e in events if any(k in ids for k in range(s,e+1))]
    return {'targetCount':len(events),'detectedCount':len(ok),'recall':len(ok)/len(events)if events else None}
def score(ref,inds,short):
    base=ref[0];observed=set().union(*(ref[i]for i in inds));odd=list(range(1,len(ref),2));hidden=set().union(*(ref[i]for i in odd));novel=hidden-base;all_dense=set().union(*ref)
    ev=event_roster(ref);he=[x for x in ev if any(i%2==1 for i in range(x[1],x[2]+1))];ne=[x for x in he if x[0]not in base];se=[x for x in ne if x[2]-x[1]+1<=short]
    missed=[(x,s,e)for x,s,e in ne if not any(i in inds for i in range(s,e+1))]
    return {'actualBaseClipT0Pairs':len(base),'actualDenseAllUniqueOriginalFacePairs':len(all_dense),'actualOddHeldAllUniqueOriginalFacePairs':len(hidden),'actualOddHeldNovelUniqueOriginalFacePairs':len(novel),'actualSelectedObservedUniqueOriginalFacePairs':len(observed),'actualObservedNovelUniqueOriginalFacePairs':len(observed-base),'actualHiddenAllUniquePairRecall':len(observed&hidden)/len(hidden)if hidden else None,'actualHiddenNovelUniquePairRecall':len(observed&novel)/len(novel)if novel else None,'actualHiddenNovelUniquePairsDetected':len(observed&novel),'actualHiddenAllEventRecall':events_metric(he,inds),'actualHiddenNovelEventRecall':events_metric(ne,inds),'actualHiddenNovelShortEventRecall':events_metric(se,inds),'actualHiddenNovelOddOnlyEventCount':sum(all(i%2 for i in range(s,e+1))for _,s,e in ne),'actualFirstMissedNovelHiddenEvents':missed[:12]}
if __name__=='__main__':
    for l in (D/'prereg.sha256').read_text().splitlines():
        h,p=l.split(maxsplit=1);assert S(D/p)==h
    for l in (D/'selection-freeze.sha256').read_text().splitlines():
        h,p=l.split(maxsplit=1);assert S(D/p)==h
    c=cfg();sch=J('selected-times.json');q=J('qualification.json');assert sch['actualPreregSHA256']==S(D/'prereg.sha256')and sch['actualQualificationSHA256']==S(D/'qualification.json')
    O=D/'private-strict';O.mkdir(exist_ok=False);results={};start_total=time.perf_counter();cpu_total=time.process_time()
    for clip in c['clips']:
        ss=sch['clips'][clip];online={};observed={}
        for arm in c['strictOrder'][clip]:
            T=time.perf_counter();C=time.process_time();p,z=read_source();rows=[]
            assert len(ss[arm])==len(set(ss[arm]))==9 and all(i%2==0 for i in ss[arm])
            for i in ss[arm]:
                v,r=call(p,z,clip,i);f=O/f'{clip}-{arm}-{i:02}.npy';np.save(f,v);r.update(nativeLatticeIndex=i,actualTimeSeconds=i/32,privateWitnessSHA256=S(f));rows.append(r)
                if i in observed:assert np.array_equal(v,observed[i][0])and r['sourceGeometrySHA256']==observed[i][1]['sourceGeometrySHA256']
                else:observed[i]=(v,r)
            online[arm]={'actualExactStrictCalls':len(rows),'actualScheduleNativeReadAndStrictWallSeconds':time.perf_counter()-T,'actualScheduleNativeReadAndStrictCPUSeconds':time.process_time()-C,'actualRows':rows}
            print(clip,arm,'verified',len(rows),'actual strict pairs',[(x['nativeLatticeIndex'],x['actualExactOriginalFacePairs'])for x in rows],'wall',online[arm]['actualScheduleNativeReadAndStrictWallSeconds'],flush=True)
        T=time.perf_counter();C=time.process_time();p,z=read_source();ref=[];refrows=[]
        for i in range(c['denseReferenceIndexCount']):
            if i in observed:v,r=observed[i];origin='frozen online exact selected sample reused';r=dict(r)
            else:
                v,r=call(p,z,clip,i);f=O/f'{clip}-reference-{i:02}.npy';np.save(f,v);r['privateWitnessSHA256']=S(f);origin='new dense reference exact sample after both schedules'
            ref.append(rawset(v));r.update(nativeLatticeIndex=i,actualTimeSeconds=i/32,actualReferenceOrigin=origin);refrows.append(r)
        ref_t=time.perf_counter()-T;ref_cpu=time.process_time()-C
        scores={a:score(ref,ss[a],c['shortEventMaxDenseSamples'])for a in ('A','B')}
        assert all(online[a]['actualExactStrictCalls']==9 for a in ('A','B')) and len(ref)==65
        union=set().union(*ref);common=set.intersection(*ref);ev=event_roster(ref)
        # Full roster of dense event IDs remains private; aggregated metrics and
        # first missed examples source-safe. No synthetic insertion or CCD.
        (O/f'{clip}-events.json').write_text(json.dumps(ev,separators=(',',':'))+'\n')
        results[clip]={'actualOnlineScheduleTimings':online,'actualReferenceRows':refrows,'actualReferenceNewStrictCalls':65-len(observed),'actualReferenceReusedStrictCalls':len(observed),'actualReferenceCompletionWallSeconds':ref_t,'actualReferenceCompletionCPUSeconds':ref_cpu,'actualDistinctDenseSourceGeometryHashes':len({x['sourceGeometrySHA256']for x in refrows}),'actualDistinctHiddenOddGeometryHashes':len({x['sourceGeometrySHA256']for x in refrows if x['nativeLatticeIndex']%2}),'actualDenseInheritedT0PairCount':len(ref[0]),'actualDenseAllStatePersistentPairCount':len(common),'actualDenseAllUniquePairs':len(union),'actualDenseTotalContiguousEvents':len(ev),'scores':scores}
        print(clip,'dense reference actual',len(union),len(ev),'A/B',scores,flush=True)
    # Source original default rest baseline as independent context after selections,
    # never counted as an A/B strict verification call or included in objective.
    p,z=read_source();rest,r=call(p,z,None,0);np.save(O/'original-default-rest.npy',rest);r['privateWitnessSHA256']=S(O/'original-default-rest.npy')
    (D/'geometry-result.json').write_text(json.dumps({'scope':'Actual original native CC0 source, strict contact exact original face pair identities with at least one fixed original left hand/forearm face; full original body context. A/B each9 online exact calls, duplicate overlapping samples computed and checked exact. Dense reference uses known selected labels and unselected65-completion true source independently evaluated only after both schedules fixed. No geometry edits, no proxy contact label promotion or continuous CCD. Authored diagnostic native motion not captured human motion.','actualPreregSHA256':S(D/'prereg.sha256'),'actualSelectionFreezeSHA256':S(D/'selection-freeze.sha256'),'actualSelectedTimesSHA256':S(D/'selected-times.json'),'actualSourceDefaultRestContact':r,'clips':results,'actualOverallStrictAndReferenceWallSeconds':time.perf_counter()-start_total,'actualOverallStrictAndReferenceCPUSeconds':time.process_time()-cpu_total,'actualPrivateWitnessSHA256':{f.name:S(f)for f in sorted(O.iterdir())}},indent=2,allow_nan=False)+'\n')
