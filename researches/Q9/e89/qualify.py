from source import *
import time
for key in ('source-qualification.sha256','source-dependencies.sha256'):
 for l in (D/key).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
t=time.perf_counter();out={}
for role in cfg()['roles']:
 q=source_rows(role);out[role]=q;print(role,q['sourceChecks'],'active min',min(x['actualActivePhysicalVerts']for x in q['actualSourceControlRows']),'max duplicate',max(x['sourcePhysicalDuplicateDeltaMaxM']for x in q['actualSourceControlRows']),'theory',q['theoreticalSelectedPayloadSavingFraction'],flush=True)
 for x in q['actualSourceControlRows']:
  if x['actualActivePhysicalVerts']<cfg()['sourceQual']['minimumTrueActivePhysicalVertsPerControl'] or x['sourcePhysicalDuplicateDeltaMaxM']>cfg()['sourceQual']['nativePhysicalDuplicateMorphDeltaMaxM']:print('FAILED SOURCE KEY',x['name'],x['actualActivePhysicalVerts'],x['sourcePhysicalDuplicateDeltaMaxM'])
dump(D/'qualification.json',{'scope':'Actual original CC0 same-author density variants, original native source qualification only known40 physique fields; no SVD, candidate, held evaluation or source modification.','creator':'Siroino Works','reference':'https://booth.pm/ja/items/8268676','sourceOnlyLockSHA256':S(D/'source-qualification.sha256'),'roles':out,'qualified':all(x['qualified']for x in out.values()),'actualWallSeconds':time.perf_counter()-t})
