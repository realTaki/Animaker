"""Source-only native Pilot original leg skin transform/pose support, no inverse estimator or original bind coordinate fit."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
S=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=PosedGLB(S);node,_,name,p=next(x for x in m.surfaces()if x[2]=='Legs/0');at=p['attributes'];F=m.triangles(name,p)
J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);W=W/W.sum(1,keepdims=True);skin=m.doc['skins'][m.nodes[node]['skin']];jn=skin['joints'];ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
labels={k:m.nodes[i]['name']for k,i in enumerate(jn)}
print('native',node,name,len(J),len(F),len(jn), 'actual nonzero bone owners',[(labels[k],int(np.sum((J==k)&(W>0)))) for k in np.unique(J[W>0])])
# Raw native actual selected current measured pose is source acquisition world P, not true bind.
# Original real authored input clips and fixed phase roster: no bind P involved.
roster=[('Walk_Loop',.23),('Run_Loop',.31),('Jump_Start',.48)]
Q0=m.parts(only=('Legs/0',),clip=roster[0][0],time=roster[0][1]*m.clip_length(roster[0][0]))[0].points
P,ix,inv,cnt=np.unique(Q0,axis=0,return_index=True,return_inverse=True,return_counts=True);I=inv[F];E=np.vstack([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]);n,l=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(P),len(P))),directed=False)
second=np.sort(W,axis=1)[:,-2];mix=second>=.1;records=[]
for k in range(n):
 rid=np.flatnonzero(l[inv]==k);faces=np.flatnonzero(l[I[:,0]]==k)
 if len(faces)<100:continue
 js=sorted({labels[j]for j in np.unique(J[rid][W[rid]>0])})
 rec={'component':int(k),'rawV':len(rid),'welded_actual_posed_V':int((l==k).sum()),'T':len(faces),'actual_mixed_second_ge_10percent_raw':int(mix[rid].sum()),'fraction_mixed':float(mix[rid].mean()),'source_positive_owner_labels':js}
 records.append(rec)
print('components >=100T',records)
# Actual source-only conditioning of observed native weighted affine matrix, no original bind vertex P.
pose=[]
for clip,f in roster:
 t=f*m.clip_length(clip);world=m.world(moved=m._at_time(clip,t));matrix=np.array([world[k]for k in jn])@ib
 M=np.einsum('vj,vjab->vab',W,matrix[J]);sv=np.linalg.svd(M[:,:3,:3],compute_uv=False);condition=sv[:,0]/np.maximum(sv[:,-1],1e-30)
 rec={'clip':clip,'phase':f,'time_s':t,'all_raw_sigma_min':float(sv[:,-1].min()),'all_raw_condition_max':float(condition.max()),'mixed_sigma_min':float(sv[mix,-1].min()),'mixed_condition_max':float(condition[mix].max()),'mixed_condition_p95':float(np.quantile(condition[mix],.95)),'components':[]}
 for c in records:
  ids=np.flatnonzero(l[inv]==c['component']);q=ids[mix[ids]]
  if not len(q):continue
  rec['components'].append({'component':c['component'],'mixed_rows':len(q),'mixed_sigma_min':float(sv[q,-1].min()),'mixed_condition_max':float(condition[q].max()),'mixed_cond_p95':float(np.quantile(condition[q],.95))})
 pose.append(rec);print(rec)
out={'source_sha256':sha(S),'source_native_part':name,'source_node':node,'original_rawV':len(J),'original_T':len(F),'joint_count':len(jn),'actually_mixed_second_influence_ge_.1_rows':int(mix.sum()),'acquisition_source_actual_pose_component_definition':'exact-position welded known actual original Walk phase .23 world points, not original bind coordinates; original source full native topology index; source original actual W/J known. Source original bind P not used to score inverse.', 'component_candidates':records,'actual_source_only_pose_condition_census':pose}
(D/'source-scout.json').write_text(json.dumps(out,indent=2)+'\n')
