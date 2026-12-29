"""Bounded broader original input pose conditioning census, no point inverse or bind P."""
from pathlib import Path
import sys,json,time
import numpy as np
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent;m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');node,_,name,p=next(x for x in m.surfaces()if x[2]=='Legs/0');at=p['attributes'];J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);W=W/W.sum(1,keepdims=True);skin=m.doc['skins'][m.nodes[node]['skin']];jn=skin['joints'];ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
# Exact known-W row vector representatives, not data-point sampling; source bind POSITION never read.
r=np.c_[J,W];_,first,iv=np.unique(r,axis=0,return_index=True,return_inverse=True)
W1=W[first];J1=J[first];mixed=np.sort(W1,axis=1)[:,-2]>=.1;st=time.monotonic();result=[]
for clip in ['Walk_Loop','Run_Loop','Sprint_Loop','Jump_Start','Jump_Loop','Jump_Land','Guard','Run_Guard']:
 for f in [.1,.3,.5,.7,.9]:
  t=f*m.clip_length(clip);q=m.world(moved=m._at_time(clip,t));mat=np.array([q[i]for i in jn])@ib
  M=np.einsum('vj,vjab->vab',W1,mat[J1]);sv=np.linalg.svd(M[:,:3,:3],compute_uv=False);cond=sv[:,0]/np.maximum(sv[:,-1],1e-30)
  # Actual raw source joint labels / coefficients exactly represented; ties stable.
  max0=float(np.max(cond));min0=float(np.min(sv[:,-1]));bad=int(np.count_nonzero((cond>10)|(sv[:,-1]<.1)))
  result.append({'clip':clip,'phase':f,'time_s':t,'actual_all_weight_supports_condition_max':max0,'all_supports_smallest_singular_min':min0,'mixed_supports_condition_max':float(cond[mixed].max()),'mixed_supports_smallest_sigma_min':float(sv[mixed,-1].min()),'supports_condition_gt10_or_sigma_lt.1':bad})
 print(clip,max(x['actual_all_weight_supports_condition_max']for x in result if x['clip']==clip),flush=True)
out={'scope':'actual original native source known skin weights and original authored joint transforms only, 8 clips x5 fixed native phases, exact unique matching raw W/J representatives; no original bind P/target measurement, no inverse','actual_raw_native_rows':len(J),'exact_unique_source_W_J_vectors':len(first),'unique_mixed_supports':int(mixed.sum()),'actual_roster':result,'elapsed_s':time.monotonic()-st}
(D/'condition-broad-census.json').write_text(json.dumps(out,indent=2)+'\n')
print('max condition',max(x['actual_all_weight_supports_condition_max']for x in result),'min sigma',min(x['all_supports_smallest_singular_min']for x in result),'time',out['elapsed_s'])
