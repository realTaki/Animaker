"""Post-qualification read-only compare known prior e44 pair to frozen new dev sample labels; no source poses."""
from source import *
from pathlib import Path
J=lambda p:json.loads(Path(p).read_text())
if __name__=='__main__':
 q=J(D/'qualification.json');assert not q['qualified']and q['actualHeldIntermediateStatesAccessed']==0
 prev=Path('${ANIMAKE_Q9_E44_ORIGINAL_STUDY}/witness.json');w=J(prev);pair=tuple(w['actualExactOriginalFacePairIDs']);t=w['actualTimeSeconds'];r=next(x for x in q['actualDevelopmentRows']if x['actualEndpointSource'][0]['sourceTimeSeconds']<t<x['actualEndpointSource'][1]['sourceTimeSeconds'])
 rows=[]
 for x in sorted(r['actualEndpointSource']+r['actualDevelopmentIntermediateSource'],key=lambda k:k['sourceTimeSeconds']):
  time=x['sourceTimeSeconds'];f=D/'private-development'/f't{int(round(time*800000)):07}.npz';assert S(f)==x['actualPrivateSourcePoseAndPairSHA256'];z=np.load(f)
  assert digest(z['P'].astype('<f8'))==x['actualSourcePhysicalPoseSHA256'] and digest(z['pairs'].astype('<i8'))==x['actualStrictOriginalPairIDsSHA256'];present=pair in {tuple(v)for v in z['pairs'].tolist()}
  rows.append({'actualSourceTimeSeconds':time,'actualSourceProperStrictPairCount':x['actualStrictOriginalPairCount'],'knownPriorPairPresentInThisActualNewSample':present,'isActualNewEndpoint':time in [a['sourceTimeSeconds']for a in r['actualEndpointSource']],'privateSourcePoseSHA256':S(f)})
 out={'scope':'Previously recorded real e44 prior known witness vs already recorded actual new e71 development time labels, no new pose or linear proxy check; source samples cannot certify continuous contact or invalidate prior witnessed pair.','previousKnownWitnessSHA256':S(prev),'actualPriorTimeSeconds':t,'actualSameOriginalPhysicalFacePairIDs':list(pair),'actualNewDevelopmentIntervalID':r['intervalID'],'actualNewSamples':rows,'knownPriorPairAlreadyPresentAtNewEndpoint':any(x['isActualNewEndpoint']and x['knownPriorPairPresentInThisActualNewSample']for x in rows),'knownPriorPairAbsentFromNovelDenominatorBecauseEndpointCovered':True,'qualificationSHA256':S(D/'qualification.json')}
 with (D/'witness-relationship.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps(out,indent=2))
