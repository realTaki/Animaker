"""Pre-label selection on actual native even-pose lattice. No strict triangle code imported."""
from source import *
import time
def pick(near,mandatory,k):
    s=list(mandatory);covered=set().union(*(near[x]for x in s));steps=[]
    while len(s)<k:
       choices=[i for i in near if i not in s]
       scores={i:(len(near[i]-covered),min(abs(i-j)for j in s),-i)for i in choices}
       j=max(choices,key=scores.get);v=scores[j]
       steps.append({'chosenNativeLatticeIndex':j,'additionalProxyPhysicalVertexPairIDs':v[0],'minimumTemporalLatticeIndexDistance':v[1]})
       s.append(j);covered.update(near[j])
    return sorted(s),steps,len(covered)
if __name__=='__main__':
    for l in (D/'prereg.sha256').read_text().splitlines():
        h,p=l.split(maxsplit=1);assert S(D/p)==h
    c=cfg();q=json.load(open(D/'qualification.json'));T=time.perf_counter();C=time.process_time()
    p,z=read_source();assert digest(np.flatnonzero(z['selected']).astype('<i8'))==q['actualRegionOriginalFaceIDsSHA256']
    init={'wallSeconds':time.perf_counter()-T,'cpuSeconds':time.process_time()-C}
    even=list(range(0,c['denseReferenceIndexCount'],c['candidateEvenIndexStride']));assert len(even)==33 and all(i%2==0 for i in even);O=D/'private-proxy';O.mkdir(exist_ok=False)
    result={}
    for clip in c['clips']:
        start=time.perf_counter();cpu=time.process_time();a=list(c['uniformScheduleIndices']);it={'actualUniformSelectionWallSeconds':time.perf_counter()-start,'actualUniformSelectionCPUSeconds':time.process_time()-cpu}
        t0=time.perf_counter();c0=time.process_time();near={};rows=[]
        for i in even:
            t=i/32;T=time.perf_counter();C=time.process_time();P,dev=state(p,z,clip,t);near[i]=proximity(P,z,c['proxyRadiusM'])
            v=np.asarray(sorted(near[i]),'<i8').reshape(-1,2);f=O/f'{clip}-{i:02}.npy';np.save(f,v)
            rows.append({'nativeLatticeIndex':i,'actualTimeSeconds':t,'actualSourceWorldGeometrySHA256':digest(P.astype('<f8')),'actualRawDuplicatePositionMaxM':dev,'actualProxyPhysicalVertexPairCount':len(v),'actualProxyPairIDsSHA256':digest(v),'actualProxyPrivateFileSHA256':S(f),'wallSeconds':time.perf_counter()-T,'cpuSeconds':time.process_time()-C})
        b,st,N=pick(near,c['sharedMandatoryScheduleIndices'],c['strictCallsPerArmPerClip'])
        assert len(a)==len(b)==len(set(a))==len(set(b))==9 and set(a)<=set(even) and set(b)<=set(even) and set(c['sharedMandatoryScheduleIndices'])<=set(a)&set(b)
        result[clip]={'A':a,'B':b,'actualBCoverageGreedySteps':st,'actualACoveredProxyPhysicalVertexPairCount':len(set().union(*(near[i]for i in a))),'actualBCoveredProxyPhysicalVertexPairCount':N,'actualProxyEvenPoseRows':rows,'actualSelectionTiming':{**it,'actualBFullEvenPoseProxyAndSelectionWallSeconds':time.perf_counter()-t0,'actualBFullEvenPoseProxyAndSelectionCPUSeconds':time.process_time()-c0}}
        print(clip,'A',a,'B',b,'proxy coverage',result[clip]['actualACoveredProxyPhysicalVertexPairCount'],N, result[clip]['actualSelectionTiming'],flush=True)
    (D/'selected-times.json').write_text(json.dumps({'scope':'Before any exact proper triangle contact predicate or dense odd native poses: both schedules fixed equal9 actual source indices, B uses actual native even-lattice world poses + nonadjacent physical vertex proximities only. Source positions private. No strict labels or hidden odd states read.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualSourceNativeSHA256':EXPECT['native'],'actualProxyInitialization':init,'clips':result},indent=2,allow_nan=False)+'\n')
