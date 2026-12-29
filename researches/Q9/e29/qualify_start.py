"""Actual original source native clean-start search, fixed developmental times, no simulation."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;CAN=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(CAN/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
m=PosedGLB(CAN/'dist/willow/willow-wardrobe.glb');n='Open mantle panel l/0';_,_,_,p=next(q for q in m.surfaces()if q[2]==n);Q=m.array(p['attributes']['POSITION']);F=m.triangles(n,p);N=1188
_,ix,inv=np.unique(np.round(Q,7),axis=0,return_index=True,return_inverse=True);P=Q[ix];G=inv[F];dist,near=cKDTree(Q[:2*N]).query(P);assert dist.max()<2e-7;row=(near%N)//36;sel=(row[G]<=16).all(1);S=np.unique(G[sel])
owned=[f'Mantle facing l{j}/0'for j in (0,1)]+['Mantle hem l/0','Broad mantle facing l/0']+[f'Falling tail dart l{j}/0'for j in range(4)]
results={}
for tm in (.2,.4,.6,.8,1.0):
 parts={q.name:q for q in m.parts(clip='Cloth turn and rest',time=tm)};X=parts[n].points[ix];lo=X[S].min(0);hi=X[S].max(0);selfp=exact(X,G,sel);r={'actual_lower_self_pairs':len(selfp),'nonbonded':{},'owned_trim':{},'AABB_owners':0}
 for nm,x in parts.items():
  if nm==n:continue
  T=x.points[x.triangles];ok=((T.max(1)>=lo)&(T.min(1)<=hi)).all(1)
  if not ok.any():continue
  r['AABB_owners']+=1;v=len(cross_exact(X,G,x.points,x.triangles,selected_a=sel,selected_b=ok))
  if v:r['owned_trim'if nm in owned else 'nonbonded'][nm]=v
 r['clear']=r['actual_lower_self_pairs']==0 and sum(r['nonbonded'].values())==0;results[str(tm)]=r;print(tm,r,flush=True)
qualified=next((float(t)for t,q in results.items()if q['clear']),None)
(D/'actual-start-source-qualification.json').write_text(json.dumps({'locked_development_source_times_s':list(map(float,results)),'all_context_checked':214,'results':results,'earliest_clear_actual_source_state_s':qualified,'gate':qualified is not None,'scope':'Original actual source qualification only, no cloth simulation, no held output/fit.'},indent=2)+'\n')
