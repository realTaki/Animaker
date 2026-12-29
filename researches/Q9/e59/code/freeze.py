"""Reversible source-native complete-component semantic visibility state, only neutral topology and authored sparse IDs."""
from neutral import *
import subprocess
def freeze_one(q,key):
 a,f,meta=support(q,key)
 if not meta['eligibleCompleteComponent']:return None
 ids=np.flatnonzero(f);assert len(ids)>0
 return {'sourceSemanticKey':key,'nativeComponentIDs':[r['id']for r in meta['components']],'inactiveOriginalNativeClothesFaceIDs':ids.tolist(),'nativeSparseVertexIDs':np.flatnonzero(a).tolist(),'candidateRetainsEveryOriginalSourceVertexTriangleUVSkinAndMorphDefinition':True,'sourceNativeShapeWeightDuringDisplayOFF':0,'optionalExplicitActiveContactDomain':'Original clothes faces excluding only inactiveOriginalNativeClothesFaceIDs; not geometry deletion or author physical repair'}
def face_mask(n,recipe,state):
 if not recipe or state not in ('ON','OFF'):raise ValueError('Unqualified whole-component or state')
 mask=np.ones(n,dtype=bool)
 if state=='OFF':mask[recipe['inactiveOriginalNativeClothesFaceIDs']]=False
 return mask
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 raw,t=source_bytes();g=load_neutral(raw);q=g['clothes'];qual=json.loads((D/'neutral-support-qualification.json').read_text());assert {k:digest(v)for k,v in g.items()}==qual['actualNeutralAttributeIdentity']
 assert all(v['eligibleCompleteComponent']and v['knownNeutralVisibleQualification']and all(a==100. for a in v['actualAuthorFullWeights'])for v in qual['targetNativeSparseMetadataQualification'].values())
 recipes={};forbidden={}
 for key in KEYS:
  rec=freeze_one(q,key);assert rec is not None
  n=len(q['T']);on=face_mask(n,rec,'ON');off=face_mask(n,rec,'OFF');on2=face_mask(n,rec,'ON')
  assert np.array_equal(on,on2) and int((~off).sum())==len(rec['inactiveOriginalNativeClothesFaceIDs'])
  rec['ONMaskSHA']=canonical(on);rec['OFFMaskSHA']=canonical(off);rec['restoredONMaskSHA']=canonical(on2);rec['lockedLocalCamera']=qual['targetNativeSparseMetadataQualification'][key]['fixedLocalCamera']
  recipes[key]=rec
 for name,r in qual['partialNativeOFFExplicitAbstention'].items():
  p,k=name.split('/');assert freeze_one(g[p],k)is None;forbidden[name]={'abstained':True,'sourceIncompleteMetadataSupport':True}
 out=D/'frozen';out.mkdir(exist_ok=False)
 result={'actualSourceFBXSHA':sha(raw),'actualNeutralQualificationSHA':hashfile(D/'neutral-support-qualification.json'),'actualOriginalNeutralAttributeIdentity':{k:digest(v)for k,v in g.items()},'recipes':recipes,'partialNativeControls':forbidden,'sourceOriginalArchiveSHA':hashfile(Z),'actualSourceTextureSHA':sha(t),'protocolSHA':hashfile(D/'protocol.md'),'candidateNoTargetShapeDisplacementOrTargetRasterAccess':True}
 wr(out/'frozen-sidecar.json',result);print('frozen sidecar SHA',hashfile(out/'frozen-sidecar.json'));print([(k,len(v['inactiveOriginalNativeClothesFaceIDs']))for k,v in recipes.items()])
