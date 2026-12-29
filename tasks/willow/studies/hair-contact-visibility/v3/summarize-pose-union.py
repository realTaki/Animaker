"""Read already archived private exposed face-pair sets, no new projection."""
import json,sys,hashlib,collections
from pathlib import Path
D=Path(sys.argv[1]);R=json.load(open(D/'result.json'));sets={};near={};rows={}
for p in R['poses']:
 n=p['pose'];A=json.load(open(D/'private'/f'{n}-visible-actual-witnesses.json'));G=A['groupOrder'];ids=set();sc=set();by=collections.defaultdict(set)
 for v in A['views'].values():
  for x in v:
   g=G[x['groupIndex']];k=(g['a'],g['b'],*x['localFaceIDs']);ids.add(k);by[(g['a'],g['b'])].add(k)
   if x['distanceToActualVisibleScalpPx'] is not None and x['distanceToActualVisibleScalpPx']<=3:sc.add(k)
 assert len(ids)==p['exposedAnyView']and len(sc)==p['exposedNearActualScalpAnyView'];sets[n]=ids;near[n]=sc;rows[n]=by
allids=set.union(*sets.values());allnear=set.union(*near.values());agg=collections.Counter(x[:2]for x in allids);ng=collections.Counter(x[:2]for x in allnear);counts={(g['a'],g['b']):g['strict_pairs']for g in R['poses'][0]['groups']};out={'scope':'Arithmetic readback from exact private exposed witness sets; same actual native face pair IDs across three poses. Any exposed means at least one exact-ray witness in supplied poses/views. Complement is not asserted covered or safe; per-pose coverage/abstention separate. No refit or rerender.','resultSHA':hashlib.sha256((D/'result.json').read_bytes()).hexdigest(),'uniqueExposedAnyPoseAndView':len(allids),'uniqueExposedAllThreePosesAtLeastOneViewEach':len(set.intersection(*sets.values())),'newlyExposedIdleComparedToRest':{n:len(s-sets['rest'])for n,s in sets.items()if n!='rest'},'unknownOrCoveredNotExposedInAnyPose':3178-len(allids),'nearActualVisibleScalpWithin3pxUniqueAnyPose':len(allnear),'groups':[{'a':k[0],'b':k[1],'strictPhysicalPairs':counts[k],'exposedUniqueAnyPose':v,'perPoseExposedUnique':{n:len(s.get(k,set()))for n,s in rows.items()},'exposedNearActualScalpUniqueAnyPose':ng[k]}for k,v in sorted(agg.items(),key=lambda kv:(-kv[1],kv[0]))]}
(D/'pose-union-summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
