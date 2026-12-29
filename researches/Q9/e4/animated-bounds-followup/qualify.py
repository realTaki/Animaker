"""Actual source GLB metadata/skin domain qualification; no held poses or render."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={'Willow':Path('${ANIMAKE_NEW_MOTION_STUDY_ROOT}/candidate-native.glb'),'Pilot':Path('${ANIMAKE_PRIOR_PILOT_STUDY}/study/baseline.glb')}
expected={'Willow':'cd1b03348927b28fbdb6df03aed0ea5274cd9c11c0d1e9fa23cdb1a76ffb02c0','Pilot':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'}
clips={'Willow':['Q4e7_new_C_Periodic_Walk','Natural blink','Joyful smile'],'Pilot':['Run_Loop','Jump_Loop']}
r={}
for k,p in files.items():
 assert sha(p)==expected[k];g=PosedGLB(p);rows=[]
 for i,_,name,pr in g.surfaces():
  if 'skin'not in g.nodes[i]:continue
  at=pr['attributes'];P=g.array(at['POSITION']);W=g.array(at['WEIGHTS_0']);J=g.array(at['JOINTS_0']);N=len(g.doc['skins'][g.nodes[i]['skin']]['joints']);sumw=W.sum(1);influence=W>0
  ok=bool(np.isfinite(P).all()and np.isfinite(W).all()and (W>=0).all()and (sumw>0).all()and (J>=0).all()and (J[influence]<N).all() and len(P)==len(W)==len(J) and W.shape[1]==4 and J.shape[1]==4)
  boneCount=len(np.unique(J[influence]));morph=len(pr.get('targets',[]));weightsets=sum(x.startswith('WEIGHTS_')for x in at)
  rows.append({'node':i,'name':name,'V':len(P),'T':len(g.triangles(name,pr)),'skinJoints':N,'actualInfluencedJoints':boneCount,'actualWeightRowSumMinMax':[float(sumw.min()),float(sumw.max())],'nonnegativeFiniteValidSkin':ok,'actualMorphTargets':morph,'weightSets':weightsets})
 timeline={}
 for nm in clips[k]:
  cl=g.clip(nm);timeline[nm]={'duration':g.clip_length(nm),'keys':g.clip_keys(nm).tolist(),'channels':len(cl['channels']),'actualAnimatedWeightChannels':[{'node':c['target']['node'],'targetCount':len(g.morph_names(c['target']['node']))}for c in cl['channels']if c['target']['path']=='weights']}
 r[k]={'path':str(p),'sha256':sha(p),'actualSkinnedPrimitiveRows':len(rows),'actualPhysicalRenderVertices':sum(x['V']for x in rows),'actualIndexedTriangles':sum(x['T']for x in rows),'actualFiniteFourWeightRows':sum(x['V']for x in rows if x['nonnegativeFiniteValidSkin']and x['weightSets']==1),'actualMorphBearingSkinPrimitives':sum(x['actualMorphTargets']>0 for x in rows),'actualWeightedBoneBoxes':sum(x['actualInfluencedJoints']for x in rows),'actualRawWeightSumMinMax':[min(x['actualWeightRowSumMinMax'][0]for x in rows),max(x['actualWeightRowSumMinMax'][1]for x in rows)],'actualSourceNativeClips':timeline,'rootNodes':[{'id':i,'name':n.get('name')}for i,n in enumerate(g.nodes)if n.get('name')in ['root','Head']],'rows':rows}
src={str(p.relative_to(R)):sha(p)for p in [R/'node_modules/three/src/objects/SkinnedMesh.js',R/'node_modules/three/src/math/Frustum.js',R/'node_modules/three/src/renderers/WebGLRenderer.js',R/'node_modules/three/src/objects/Mesh.js',R/'node_modules/three/examples/jsm/exporters/GLTFExporter.js',R/'node_modules/three/examples/jsm/loaders/GLTFLoader.js']}
r0={'scope':'Actual original authorized native role GLB metadata, standard four-weight data and clip roster. No held rendered or sampled. Same original source geometry.','sources':r,'pinnedThreeSourceSHA256':src,'threeVersion':'0.179.1','sourceAuthority':'Existing local official Three source SkinnedMesh.computeBoundingSphere auto once, explicit per-frame recompute when animated; Frustum.intersectsObject caches unless boundingSphere null; actual previous Q4/e7 culling witness separate.'}
(D/'qualification.json').write_text(json.dumps(r0,indent=2)+'\n')
print({k:{a:v for a,v in z.items()if a!='rows'and a!='actualSourceNativeClips'}for k,z in r.items()})
for k,z in r.items():
 print(k,[(n,v['duration'],v['channels'],v['actualAnimatedWeightChannels'])for n,v in z['actualSourceNativeClips'].items()])
