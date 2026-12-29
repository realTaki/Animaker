"""Read-only separate actual Pilot Hair influence census; no hair-pose simulation."""
import sys,hashlib,json,collections
from pathlib import Path
import numpy as np
repo,src,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(src)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
m=PosedGLB(src);node,_,name,p=next(x for x in m.surfaces()if x[2]=='Hair/0')
at={k:m.array(v)for k,v in p['attributes'].items()}
P,J,W=at['POSITION'],at['JOINTS_0'],at['WEIGHTS_0'];F=m.triangles(name,p)
sk=m.doc['skins'][m.doc['nodes'][node]['skin']];effective=np.zeros((len(P),len(sk['joints'])),float)
for i in range(J.shape[1]):np.add.at(effective,(np.arange(len(P)),J[:,i]),W[:,i])
used=np.flatnonzero(effective.max(0)>1e-7);names=[m.doc['nodes'][sk['joints'][int(j)]].get('name')for j in used]
_,inv,n=np.unique(P,axis=0,return_inverse=True,return_counts=True)
groups=collections.defaultdict(list)
for i,g in enumerate(inv):groups[int(g)].append(i)
duplicates=[g for g in groups.values()if len(g)>1]
delta=np.array([np.max(np.ptp(effective[g],axis=0))for g in duplicates])
hair_targets={int(sk['joints'][i])for i in used if names[list(used).index(i)].startswith('hair')}
animated=[]
for clip in m.doc['animations']:
 hits=[c for c in clip['channels']if c['target'].get('node')in hair_targets]
 if hits:animated.append({'name':clip['name'],'directHairJointChannelCount':len(hits)})
r={'scope':'Separate real existing Pilot native Hair applicability census; exact rest-position groups, not inferred source topology or simulated hair sway. No dynamical hair claim.','sourceSHA':sha(src),'part':name,'vertices':len(P),'triangles':len(F),'effectiveUsedJoints':len(used),'effectiveHairChainJoints':len(hair_targets),'exactDuplicatePositionGroups':len(duplicates),'rowsInDuplicateGroups':sum(map(len,duplicates)),'weightDisagreeGroupsGt1eMinus7':int((delta>1e-7).sum()),'maxEffectiveWeightDifference':float(delta.max()),'nativeClips':len(m.doc['animations']),'clipsWithDirectHairJointChannels':animated}
out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(r)
