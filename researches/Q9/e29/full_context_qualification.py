"""Actual source-only lower shell vs all native owner contexts; no simulation."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;CAN=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(CAN/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
m=PosedGLB(CAN/'dist/willow/willow-wardrobe.glb');n='Open mantle panel l/0';_,_,_,p=next(q for q in m.surfaces()if q[2]==n);Q=m.array(p['attributes']['POSITION']);F=m.triangles(n,p);N=1188
_,ix,inv=np.unique(np.round(Q,7),axis=0,return_index=True,return_inverse=True);P0=Q[ix];G=inv[F];near=cKDTree(Q[:2*N]).query(P0);assert near[0].max()<2e-7;row=(near[1]%N)//36;sel=(row[G]<=16).all(1);S=np.unique(G[sel])
owned=[f'Mantle facing l{j}/0'for j in (0,1)]+['Mantle hem l/0','Broad mantle facing l/0']+[f'Falling tail dart l{j}/0'for j in range(4)];results={}
for tm in (0.,1.25):
 parts={q.name:q for q in m.parts(clip='Cloth turn and rest',time=tm)};X=parts[n].points[ix];lo=X[S].min(0);hi=X[S].max(0);r={'all_source_context_count':len(parts)-1,'tested_AABB_owners':[],'actual_nonbonded_strict_positive':{},'actual_owned_attached_strict_positive':{},'all_nonbonded_strict_occurrences':0}
 for nm,x in parts.items():
  if nm==n:continue
  T=x.points[x.triangles];ok=((T.max(1)>=lo)&(T.min(1)<=hi)).all(1)
  if not ok.any():continue
  r['tested_AABB_owners'].append(nm);count=len(cross_exact(X,G,x.points,x.triangles,selected_a=sel,selected_b=ok))
  if count:r['actual_owned_attached_strict_positive' if nm in owned else 'actual_nonbonded_strict_positive'][nm]=count
 r['all_nonbonded_strict_occurrences']=sum(r['actual_nonbonded_strict_positive'].values());r['all_owned_attach_strict_occurrences']=sum(r['actual_owned_attached_strict_positive'].values())
 results[str(tm)]=r;print(tm,r,flush=True)
(D/'full-context-source-qualification.json').write_text(json.dumps({'actual_source_clip_rest_and_dev_only':results,'actual_source_owner_semantic_roster':owned,'scope':'All original actual native owner meshes, exact lower target shell region. AABB only prunes, strict actual triangle pairs scored. Actual owned trim contacts reported separately, not declared harmless. No fit/simulation.'},indent=2)+'\n')
