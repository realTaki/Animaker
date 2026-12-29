"""Exact existing authorized native source weights and support ancestry only; no candidate/held evaluation."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
P=Path('${ANIMAKE_PRIOR_STOCKING_STUDY}/private/source.glb')
g=PosedGLB(P);mp=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
mapping={'Hips':'pelvis','Spine':'spine_01','Chest':'spine_02','Neck':'neck_01','Head':'Head'}
for s in ('L','R'):
 for n,k in [('UpperLeg','thigh'),('LowerLeg','calf'),('Foot','foot'),('Toe','ball'),('Shoulder','clavicle'),('UpperArm','upperarm'),('LowerArm','lowerarm'),('Hand','hand'),('ThumbProximal','thumb_01'),('ThumbIntermediate','thumb_02'),('ThumbDistal','thumb_03'),('IndexProximal','index_01'),('IndexIntermediate','index_02'),('IndexDistal','index_03'),('MiddleProximal','middle_01'),('MiddleIntermediate','middle_02'),('MiddleDistal','middle_03'),('RingProximal','ring_01'),('RingIntermediate','ring_02'),('RingDistal','ring_03'),('LittleProximal','pinky_01'),('LittleIntermediate','pinky_02'),('LittleDistal','pinky_03')]:mapping[n+'_'+s]=k+'_'+s.lower()
mn={n.get('name')for n in mp.nodes};tv={n.get('name')for n in g.nodes};miss={k:v for k,v in mapping.items()if k not in tv or v not in mn}
mapping={k:v for k,v in mapping.items()if k in tv and v in mn}
def owner(j):
 # All unmapped helpers retain original local bind matrices, so their skin matrices share their closest mapped ancestor
 # IF exact original bind relation supports it. Later numerical actual pose check required.
 while g.nodes[j].get('name')not in mapping and j in g.parent:j=g.parent[j]
 return g.nodes[j].get('name')
res={}
for i,k,n,p in g.surfaces():
 at=p['attributes'];S=sum(q.startswith('WEIGHTS_')for q in at)
 if not S:continue
 wi=np.hstack([g.array(at[f'WEIGHTS_{s}'])for s in range(S)]);ji=np.hstack([g.array(at[f'JOINTS_{s}'])for s in range(S)]).astype(int)
 wi=wi/wi.sum(1,keepdims=True);r=g.doc['skins'][g.nodes[i]['skin']]['joints'];names=[g.nodes[k]['name']for k in r];groups=[owner(k)for k in r];cnt=(wi>1e-6).sum(1);more=cnt>4;effective=np.array([len(set(groups[j]for j,z in zip(q,x)if z>1e-6))for q,x in zip(ji,wi)]);tail=(1-np.sort(wi,axis=1)[:,-4:].sum(1))
 rr={'actual_source_V':len(wi),'actual_sets':S,'max_positive_weights':int(cnt.max()),'actual_5plus_rows':int(more.sum()),'actual_5plus_tail_p50_p95_max':np.percentile(tail[more],[50,95,100]).tolist()if more.any()else [],'ancestry_group_count_among_5plus':dict(collections.Counter(map(int,effective[more]))),'actual_5plus_with_5plus_ancestor_groups':int((more&(effective>4)).sum()),'actual_group_labels_used':sorted(set(groups[j]for q,x in zip(ji[more],wi[more])for j,z in zip(q,x)if z>1e-6))}
 res[n]=rr;print(n,rr,flush=True)
out={'native_source_glb_sha256':sha(P),'source_original_cc0_catalog':'https://booth.pm/ja/items/8664885','source_scope':'Existing exact Sick v1.1 derived six-owner native body/cloth source from Q9/e27, authentic FBX weights. Those old diagnostic pose clips are not source-authored motion, not reused as main new motion. No original valid native motion identified in original FBX or Unity metadata. No fit or candidate. Ancestry equivalence conditional on helpers retaining original rigid local transform and valid native bind relation; numerical confirmation required.','source_original_target_joint_mapping_candidate':mapping,'missing_mapping':miss,'actual_source_owners':res,'source_motion':'Pilot R212 actual authored native clip source only, mapping proposal not yet run','pilot_actual_authored_source_sha256':sha(C/'dist/pilot/anime-pilot-quad.glb'),'native_source_original_clip_names':[a['name']for a in g.doc.get('animations',[])]}
(D/'actual-weight-support-census.json').write_text(json.dumps(out,indent=2)+'\n')
