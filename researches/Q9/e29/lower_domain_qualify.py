"""Actual existing source lower mantle domain at a natural material cut, qualification only."""
import sys,json,hashlib,collections
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;CAN=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(CAN/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
m=PosedGLB(CAN/'dist/willow/willow-wardrobe.glb');name='Open mantle panel l/0';_,_,_,pr=next(q for q in m.surfaces()if q[2]==name);Q=m.array(pr['attributes']['POSITION']);F=m.triangles(name,pr);N=1188;W=36
# Exact geometric duplicate shell rim map into authored front/back 2 x regular grid.
_,idx,raw=np.unique(np.round(Q,7),axis=0,return_index=True,return_inverse=True);P0=Q[idx];G=raw[F];nearest=cKDTree(Q[:2*N]).query(P0);assert nearest[0].max()<2e-7;native=nearest[1]%N;row=native//W
# Semantic broad lower 1/2 band (v <= .5), not selecting isolated lowest-contact vertices.
selected=(row[G]<=16).all(1);fixed=row>=16;soft=(row>=14)&(row<16);free=row<14
owners=['Bare leg l/0','Bare leg r/0','Linen shorts panel l/0','Linen shorts panel r/0','Bodice - eight panel stays/0','Shoulders and nape/0','Bishop sleeve l/0','Bishop sleeve r/0','Open mantle panel r/0','Broad mantle facing r/0','Mantle hem r/0']
records={};ref=None
for t in (0.,1.25):
 a={q.name:q for q in m.parts(clip='Cloth turn and rest',time=t)};X=a[name].points[idx];p=exact(X,G,np.ones(len(G),bool));affected=p[selected[p].any(1)];count={}
 for n in owners:
  z=a[n];v=z.points[z.triangles];keep=((v.max(1)>=X.min(0))&(v.min(1)<=X.max(0))).all(1)
  count[n]=len(cross_exact(X,G,z.points,z.triangles,selected_a=selected,selected_b=keep))if keep.any()else 0
 # Rest and development actual source axial material row P (world); rigid component motion removed via Kabsch of fixed upper mid edges.
 mid=(a[name].points[:N]+a[name].points[N:2*N])*.5
 if ref is None:ref=mid.copy();dyn=None
 else:
  anchor=np.arange(N)//W>=16;p0=ref[anchor];p1=mid[anchor];H=(p0-p0.mean(0)).T@(p1-p1.mean(0));u,s,vh=np.linalg.svd(H);R=u@vh
  if np.linalg.det(R)<0:u[:,-1]*=-1;R=u@vh
  pred=(ref-p0.mean(0))@R+p1.mean(0);disp=np.linalg.norm(mid-pred,axis=1)*1000;lo=np.arange(N)//W<14;dyn={'lower_free_rms_nonrigid_vs_upper_fit_mm':float(np.sqrt(np.mean(disp[lo]**2))),'lower_free_max_nonrigid_vs_upper_fit_mm':float(disp[lo].max()),'upper_fit_RMS_mm':float(np.sqrt(np.mean(disp[anchor]**2)))}
 records[str(t)]={'actual_full_self':len(p),'lower_selected_self_pairs':len(affected),'lower_selected_cross_nonbonded_context':count,'native_middle_motion_diagnostic':dyn,'source_full_self_pair_rest_y_ranges_mm':[(float(P0[G[i]].mean(0)[1]*1000),float(P0[G[j]].mean(0)[1]*1000))for i,j in p[:5]]}
 print(t,records[str(t)],flush=True)
r={'actual_source_lower_material_v_max':.5,'lower_actual_mid_grid_V_including_cut':17*36,'hard_cut_mid_rows':36,'soft_mid_rows':72,'free_mid_rows':14*36,'selected_actual_shell_T':int(selected.sum()),'selected_actual_shell_V':len(np.unique(G[selected])),'original_complete_panel_T':len(F),'source_development_only':records,'scope':'Known semantic lower-half domain of actual original skirt/coat, native source geometry unchanged, no simulation executed. Source whole-shell inherited top contacts remain outside selected region. Attached trim motion map not yet qualified.'}
(D/'lower-domain-qualification.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items()if k!='source_development_only'},indent=2))
