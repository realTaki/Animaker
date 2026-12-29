"""Source-only inspection: exact standard ordered skin domains and positive-weight palettes."""
from pathlib import Path
import json,hashlib
from glb import GLB,S,SOURCE,refs
import numpy as np
D=Path(__file__).parent
def grouping(g):
 d=g.doc;skins=d['skins'];original=skins[0];bones=original['joints'];ibm=g.array(original['inverseBindMatrices']);assert len(bones)==len(set(bones)) and ibm.shape==(len(bones),16) and ibm.dtype==np.float32
 same=[];skinAccessors=set()
 for k,s in enumerate(skins):
  assert set(s)=={'joints','inverseBindMatrices','skeleton'} and s['joints']==bones and s['skeleton']==original['skeleton']
  assert np.array_equal(g.array(s['inverseBindMatrices']).view('u1'),ibm.view('u1'));skinAccessors.add(s['inverseBindMatrices'])
 groups=[];nodes=[];meshIDs=set();oldJ=set();zero=0;pos=0;counts=[];maxsum=0.;fullWeightJoints=set()
 for i,n in enumerate(d['nodes']):
  if 'skin'not in n:continue
  assert n['mesh']not in meshIDs;meshIDs.add(n['mesh'])
  pp=d['meshes'][n['mesh']]['primitives'];assert len(pp)==1
  a=pp[0]['attributes'];assert set(x for x in a if x.startswith('JOINTS_')or x.startswith('WEIGHTS_'))=={'JOINTS_0','WEIGHTS_0'}
  J=g.array(a['JOINTS_0']);W=g.array(a['WEIGHTS_0']);oldJ.add(a['JOINTS_0']);assert J.shape==W.shape and J.shape[1]==4 and J.dtype.kind=='u' and W.dtype==np.float32 and np.all(J<len(bones)) and np.isfinite(W).all() and np.all(W>=0)and np.all(W.sum(1)>0)
  used=set(np.asarray(bones)[J[W>0]].tolist());assert len(used)<=128
  fit=[(len(b|used)-len(b),j)for j,b in enumerate(groups)if len(b|used)<=128]
  if fit:_,k=min(fit);groups[k]|=used
  else:k=len(groups);groups.append(set(used))
  nodes.append({'node':i,'mesh':n['mesh'],'oldSkin':n['skin'],'group':k,'actualPositiveUniqueGlobalJoints':len(used),'actualVertices':len(J),'actualPositiveWeightSlots':int((W>0).sum()),'actualZeroWeightSlots':int((W==0).sum())})
  counts.append(len(used));zero+=int((W==0).sum());pos+=int((W>0).sum());maxsum=max(maxsum,float(np.max(abs(W.sum(1)-1))));fullWeightJoints|=used
  # actual source skin mesh accessor must not silently shared with an unskinned mesh/other semantics
 assert all('skin'not in n or 0<=n['skin']<len(skins)for n in d['nodes'])
 palettes=[[b for b in bones if b in s]for s in groups]
 assert len(palettes)<=32 and all(0<len(x)<=128 for x in palettes)
 ibViews={d['accessors'][k]['bufferView']for k in skinAccessors}
 return {'actualNativeSkins':len(skins),'actualOriginalJointCountPerSkin':len(bones),'actualDistinctOrderedSkinDomains':1,'actualOriginalBindAccessors':len(skinAccessors),'actualOriginalBindViews':len(ibViews),'actualOriginalBindViewBytes':sum(d['bufferViews'][v]['byteLength']for v in ibViews),'actualPositiveWeightJointUnion':len(fullWeightJoints),'actualPositiveWeightSlots':pos,'actualZeroWeightSlots':zero,'actualMaximumNativeWeightSumDeviation':maxsum,'actualPerPrimitiveJointMinMedianMax':[min(counts),float(np.median(counts)),max(counts)],'actualProspectiveGroupCounts':[len(p)for p in palettes],'actualProspectiveGroups':palettes,'actualOriginalSkinnedNodes':nodes,'actualOriginalJointAccessors':sorted(oldJ),'actualOriginalBindAccessorsIDs':sorted(skinAccessors),'actualOriginalRoot':original['skeleton'],'actualSourceBoneOrder':bones}
if __name__=='__main__':
 res={}
 for role,v in SOURCE.items():
  assert S(v['path'])==v['sha256'];g=GLB(v['path']);r=grouping(g)
  r.update(sourceSHA256=v['sha256'],actualSourceFileBytes=g.path.stat().st_size,actualNativeMeshCount=len(g.doc['meshes']),actualNativeNodeCount=len(g.doc['nodes']),actualOriginalAnimationCount=len(g.doc.get('animations',[])),actualSourceExtensions=g.doc.get('extensionsUsed',[]))
  res[role]=r;print(role,{k:x for k,x in r.items()if k not in ['actualProspectiveGroups','actualOriginalSkinnedNodes','actualOriginalJointAccessors','actualOriginalBindAccessorsIDs','actualSourceBoneOrder']},flush=True)
 (D/'qualification.json').write_text(json.dumps({'scope':'Actual existing native GLB standard schema, positive-weight global joint order and exact IBM domains. This is source-only grouping qualification, not output or held.','actualRoles':res,'allQualified':True},indent=2)+'\n')
