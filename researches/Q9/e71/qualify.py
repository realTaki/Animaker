"""Fresh actual source development only; no cubic proxy or held intermediate labels."""
from source import *
from schedule import roster
from broadphase import swept_candidates
from strict_crossing_gate import exact
import time
def dump(p,v):
 with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def pairs(x):return set(map(tuple,x.tolist()))
if __name__=='__main__':
 for line in (D/'qualification-lock.sha256').read_text().splitlines():
  h,f=line.split(maxsplit=1);assert S(D/f)==h
 c=cfg();sc=J if False else __import__('json').loads((D/'locked-schedule.json').read_text());assert sc['intervals']==roster()
 p,z=read_source();assert p.clip_length(c['clip'])==c['clipDurationSeconds'];F=z['F'];sel=z['selected'];O=D/'private-development';O.mkdir(exist_ok=False);t=time.perf_counter();rows=[];novel_all=set();cache={}
 def state_at(t0):
  if t0 in cache:return cache[t0]
  a=time.perf_counter();P,dup=state(p,z,c['clip'],t0);assert dup<=c['qualification']['sourceMaxDuplicateGapM']
  v=exact(P,F,sel);s=pairs(v);area=np.linalg.norm(np.cross(P[F][:,1]-P[F][:,0],P[F][:,2]-P[F][:,0]),axis=1)
  name=f't{int(round(t0*800000)):07}.npz';f=O/name;np.savez_compressed(f,P=P,pairs=np.asarray(sorted(s),'<i8').reshape(-1,2))
  xx={'sourceTimeSeconds':t0,'actualSourcePhysicalPoseSHA256':digest(P.astype('<f8')),'actualStrictOriginalPairIDsSHA256':digest(np.asarray(sorted(s),'<i8').reshape(-1,2)),'actualStrictOriginalPairCount':len(s),'actualRawDuplicatePoseGapM':dup,'actualPhysicalDegenerateTriangles':int((area<=c['qualification']['degenerateTwiceAreaM2']).sum()),'actualSelectedDegenerateTriangles':int(((area<=c['qualification']['degenerateTwiceAreaM2'])&sel).sum()),'actualPrivateSourcePoseAndPairSHA256':S(f),'actualStrictNativeReadWallSeconds':time.perf_counter()-a}
  cache[t0]=(P,s,xx);return cache[t0]
 for row in sc['intervals']:
  if row['split']!='development':continue
  t0,t1=row['endpointsSeconds'];P0,E0,r0=state_at(t0);P1,E1,r1=state_at(t1);E=E0|E1;middle=[state_at(v)for v in row['actualIntermediateSeconds']];actual=set.union(*(v[1]for v in middle));novel=actual-E;novel_all|=novel
  t2=time.perf_counter();sw=swept_candidates(P0,P1,F,sel);dt=time.perf_counter()-t2;ro={'intervalID':row['id'],'actualEndpointSource':[r0,r1],'actualDevelopmentIntermediateSource':[x[2]for x in middle],'actualEndpointOriginalPairUnionCount':len(E),'actualIntermediateOriginalPairUnionCount':len(actual),'actualNovelIntermediatePairIDsCount':len(novel),'actualFirstNovelIntermediatePairs':sorted(novel)[:12],'actualLinearEndpointSweptAABBCandidateCount':len(sw),'actualSweptAABBWallSeconds':dt,'actualSweptAABBPairIDsSHA256':digest(sw),'actualNovelIntermediatePairsOutsideLinearEndpointAABBCandidateCount':len(novel-pairs(sw))}
  rows.append(ro);print(row['id'],len(E),len(actual),len(novel),'sw',len(sw),'outside linear sweep',ro['actualNovelIntermediatePairsOutsideLinearEndpointAABBCandidateCount'],flush=True)
 gate={'actualNovelDistinctOriginalSourcePairsEnough':len(novel_all)>=c['qualification']['minNovelDistinctOriginalPhysicalPairs'],'actualDevelopmentIntervalsWithNovelPairsEnough':sum(x['actualNovelIntermediatePairIDsCount']>0 for x in rows)>=c['qualification']['minDevelopmentIntervalsWithNovelPairs'],'actualSweptWorkloadBounded':all(x['actualLinearEndpointSweptAABBCandidateCount']<=c['qualification']['maxSweptAABBPairsPerInterval']for x in rows)}
 q={'scope':'Fresh actual source-only development qualification, original native authored diagnostic motion and true original physical native pair IDs. Seven source intermediate sampled labels per dev interval, not continuous truth. No proxy cubic output, no held native intermediate access, no geometry edits. Historical prior e44 true source odd-only witness explicitly known.','actualSourceSHA256':EXPECT['native'],'actualOriginalPhysicalVertices':len(z['sourcePhysicalP']),'actualRawRenderVertices':len(z['rawRestP']),'actualOriginalPhysicalTriangles':len(F),'actualOriginalSelectedRegionTriangles':int(sel.sum()),'actualStableOriginalPhysicalFaceRosterSHA256':digest(F.astype('<i8')),'actualLockedNewScheduleSHA256':S(D/'locked-schedule.json'),'actualPreviouslyKnownE44GeometryResultSHA256':S(Path('${ANIMAKE_Q9_E44_ORIGINAL_STUDY}/geometry-result.json')),'actualDevelopmentRows':rows,'actualDevelopmentNovelDistinctOriginalPairIDs':len(novel_all),'actualDevelopmentNovelIntervalPairOccurrences':sum(x['actualNovelIntermediatePairIDsCount']for x in rows),'actualDevelopmentIntervalsWithNovelPairs':sum(x['actualNovelIntermediatePairIDsCount']>0 for x in rows),'actualSourceOnlyDistinctDevelopmentEndpointOrIntermediateStates':len(cache),'actualHeldIntermediateStatesAccessed':0,'gates':gate,'qualified':all(gate.values()),'actualSourceOnlyWallSeconds':time.perf_counter()-t}
 dump(D/'qualification.json',q);print(json.dumps({k:v for k,v in q.items()if k!='actualDevelopmentRows'},indent=2))
