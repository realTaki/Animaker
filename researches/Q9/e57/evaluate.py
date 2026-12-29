"""Actual original author polygon identity evaluated only after all candidate metadata frozen."""
from pathlib import Path
import json,hashlib,time
from collections import Counter
import numpy as np
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
from edges import eligible
J=lambda f:json.load(open(D/f))
if __name__=='__main__':
 for l in (D/'candidate-freeze.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 c=J('fit-config.json');line=J('source-lineage.json');q=J('qualification.json');r=J('fit-result.json')
 assert r['actualPreregSHA256']==S(D/'prereg.sha256')and r['actualFitConfigSHA256']==S(D/'fit-config.json')
 out={};t0=time.monotonic()
 for k,role in r['roles'].items():
    f=D/c['inputs'][k]['path'];assert S(f)==role['actualInputSHA256']==line['roles'][k]['actualObservedSanitizedNPZSHA256']
    mesh=np.load(f);P,T,UV,N,M=[mesh[z]for z in ('P','T','UV','N','M')];priv=D/'evaluator-private'/f'{k}.npz';assert S(priv)==line['roles'][k]['actualPrivateEvaluatorTruthNPZSHA256']
    truth=np.load(priv);t=np.asarray(truth['actualOriginalNativeTrueQuadPairShuffledTriangleIDs'],int);truthSet=set(map(tuple,t.tolist()));arity=truth['actualOriginalNativePolygonArity'];pid=truth['actualOriginalNativePolygonOrdinal'];assert len(t)==len(truthSet)==line['roles'][k]['actualSourceTrueOriginalQuadCountMetadataOnly']and len(arity)==len(T)
    E,stats,deg=eligible(mesh,c['minimumTriangleNormalArea2M2'],c['sourceUVEdgeCoordinateContinuityTolerance'],c['sourceUVUsefulArea2NormalizedThreshold'])
    edgeMap={x[:2]:x for x in E};eligibleSet=set(edgeMap);te=truthSet&eligibleSet;assert len(edgeMap)==role['actualSharedEligibleEdges']
    rr={'actualSourceInputSHA256':S(f),'actualPrivateTrueNativePolygonPairingSHA256':S(priv),'actualSourceV':len(P),'actualSourceT':len(T),'actualActualNativeAuthoredQuadPairs':len(t),'actualOriginalNativeStandaloneTriangles':int((arity==3).sum()),'actualTrueNativePairingsEligibleCommonGraph':len(te),'actualNativeTruePairingEligibleCoverage':len(te)/len(t),'actualEligibleGraphEdges':len(E),'actualSourceOriginalFacetIndexAndCornerAttributesUnchangedAsOutputIsMetadataOnly':True,'actualFixedK':role['actualKFromTriangleCount'],'arms':{}}
    for a,v in role['arms'].items():
       file=D/'candidate-metadata'/f'{k}-{a}.npz'
       if not v['actualCandidateCreated']:
          rr['arms'][a]={'actualCandidateCreated':False,'actualSolverAcceptance':False};continue
       assert S(file)==v['actualCandidateMetadataSHA256'];n=np.load(file);pair=np.asarray(n['pairs'],int);ps=set(map(tuple,pair.tolist()));assert len(pair)==len(ps)==role['actualKFromTriangleCount']and len(np.unique(pair))==2*len(pair)and ps<=eligibleSet
       # Exact metadata must reference and cover the two original observed source triangles only; retained original common diagonal, same native corner UVs verified.
       for j,(x,y)in enumerate(pair):
          e=edgeMap[(x,y)];assert np.array_equal(n['perimeter'][j],e[2])and np.array_equal(n['originalUVPerimeter'][j],e[3])and np.array_equal(n['originalSharedEdge'][j],e[5])and np.array_equal(n['oppositeVertices'][j],e[6])
          a0=set(T[x])|set(T[y]);b0=set(n['perimeter'][j]);assert len(a0)==4 and a0==b0 and set(T[x])&set(T[y])==set(n['originalSharedEdge'][j])
       good=ps&truthSet;wrong=ps-truthSet;badStandalone=sum(int(arity[x]==3)+int(arity[y]==3)for x,y in ps);badp=sum(arity[x]==3 or arity[y]==3 for x,y in ps)
       rr['arms'][a]={'actualCandidateCreated':True,'actualSolverAcceptance':v['actualSolverAcceptance'],'actualSelectedPairCount':len(ps),'actualCorrectAuthorNativePairCount':len(good),'actualIncorrectPairCount':len(wrong),'actualNativeExactPairPrecision':len(good)/len(ps),'actualNativeAllQuadRecall':len(good)/len(truthSet),'actualEligibleAuthorQuadRecall':len(good)/len(te),'actualAuthoredStandaloneTriangleIncidencesWronglyGrouped':int(badStandalone),'actualWrongPairContainingAuthoredStandaloneTriangleCount':int(badp),'actualCrossAuthoredPolygonPairCount':int(sum(pid[x]!=pid[y]for x,y in ps)),'actualBothQuadHalvesButWrongPairCount':int(sum(arity[x]==4 and arity[y]==4 and pid[x]!=pid[y]for x,y in ps)),'actualOriginalUnderlyingTriangleMaterialUVFacetIdentityExactMetadataOnly':True}
    out[k]=rr;print(k,rr['arms'],flush=True)
 ok=all(v['arms'][a].get('actualCandidateCreated')for v in out.values()for a in 'AB')
 if ok:
    macro={a:float(np.mean([v['arms'][a]['actualNativeExactPairPrecision']for v in out.values()]))for a in 'AB'}
 else:macro={}
 g={'G1 actual two source inputs exactly verified, hidden truth only opened after candidate freeze; no geometry changed':q['actualAllSourcesQualified'] and len(out)==2,
 'G2 matched exact K both roles/arms, no repeated source triangle, accepted same optimal or bounded MIP solver and native metadata identity':ok and all(v['arms'][a]['actualSolverAcceptance']and v['arms'][a]['actualSelectedPairCount']==v['actualFixedK']and v['arms'][a]['actualOriginalUnderlyingTriangleMaterialUVFacetIdentityExactMetadataOnly']for v in out.values()for a in 'AB'),
 'G3 B macro true native original-pair precision improves >=2 percentage points, no role loses >1pp':ok and macro['B']-macro['A']>=c['minimumMacroPrecisionGainB']and all(v['arms']['B']['actualNativeExactPairPrecision']>=v['arms']['A']['actualNativeExactPairPrecision']-c['perRolePrecisionNoninferiorTolerance']for v in out.values()),
 'G4 B true original-pair precision >=90% and all original native quad recall>=80% each domain':ok and all(v['arms']['B']['actualNativeExactPairPrecision']>=c['absolutePrecisionFloorB']and v['arms']['B']['actualNativeAllQuadRecall']>=c['absoluteAllNativeQuadRecallFloorB']for v in out.values()),
 'G5 B no more authored standalone native triangle incidences wrongly grouped than A each domain':ok and all(v['arms']['B']['actualAuthoredStandaloneTriangleIncidencesWronglyGrouped']<=v['arms']['A']['actualAuthoredStandaloneTriangleIncidencesWronglyGrouped']for v in out.values())}
 g={k:bool(v)for k,v in g.items()}
 z={'scope':'Actual original native authored mixed triangle/quad CC0 geometry; deterministic fan triangulation of original source, shuffled triangle/vertex ordinals and cyclic rotation remove native ordering leak. A/B recover metadata grouping of exactly retained actual source triangle facets, no shape or retopology change. Truth original source polygons read only evaluator after joint candidate freeze. Both are paired deterministic optimization using geometry vs geometry and UV, not generic quad reconstruction or artist acceptance. Original source body inherited degenerate triangles remain.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualFitResultSHA256':S(D/'fit-result.json'),'actualSourceLineageSHA256':S(D/'source-lineage.json'),'actualEvaluationWallSeconds':time.monotonic()-t0,'actualMacroPrecision':macro,'roles':out,'gates':g,'passed':sum(g.values()),'total':len(g),'strictPass':all(g.values())}
 (D/'result.json').write_text(json.dumps(z,indent=2)+'\n');print('GATES',g,macro,flush=True)
