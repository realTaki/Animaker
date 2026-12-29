"""Source-only actual native cloth topology, authored animation and anchor qualification."""
import sys,hashlib,json,collections
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;CAN=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(CAN/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
P=CAN/'dist/willow/willow-wardrobe.glb';assert hashlib.sha256(P.read_bytes()).hexdigest()=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751';g=PosedGLB(P)
sur={n:(node,pr)for node,_,n,pr in g.surfaces()};pan=['Open mantle panel l/0','Open mantle panel r/0'];sz=(35+1)*(32+1);assert sz==1188
def weld_pos(P):
 # Exact physical source position weld criterion1e-7, no source geometry edit.
 V=np.round(P,7);_,ix,inv=np.unique(V,axis=0,return_index=True,return_inverse=True);assert np.max(np.linalg.norm(P-P[ix][inv],axis=1))<2e-7
 return ix,inv
panel={}
for n in pan:
 node,pr=sur[n];at=pr['attributes'];Q=g.array(at['POSITION']);F=g.triangles(n,pr);assert len(Q)==2652 and len(F)==4748;front=Q[:sz];back=Q[sz:2*sz];t=np.linalg.norm(front-back,axis=1);skin=g.doc['skins'][g.nodes[node]['skin']];J=g.array(at['JOINTS_0']);W=g.array(at['WEIGHTS_0']);jn=np.array([g.nodes[i]['name']for i in skin['joints']]);secondary=np.array([name.startswith('mantle')for name in jn]);frac=np.sum(W*secondary[J],axis=1);c=(frac[:sz]+frac[sz:2*sz])*.5
 ix,inv=weld_pos(Q);physicalF=inv[F];E=collections.Counter(tuple(sorted((int(i),int(j))))for f in physicalF for i,j in zip(f,np.roll(f,-1)));panel[n]={'source_raw_V':len(Q),'source_T':len(F),'physical_weld_V':len(ix),'all_closed_edges':all(n==2 for n in E.values()),'source_native_mid_grid_V':sz,'front_back_thickness_mm_min_med_max':np.percentile(t*1000,[0,50,100]).tolist(),'front_back_weight_secondary_fraction_max_difference':float(np.max(np.abs(frac[:sz]-frac[sz:2*sz]))),'native_nonsecondary_hard_mid_count':int((c<=1e-8).sum()),'native_soft_mid_count':int(((c>1e-8)&(c<.999999)).sum()),'native_free_mid_count':int((c>=.999999).sum())}
 # source exact original duplicated rim vertices must be native pose consistent across structure.
 panel[n]['raw_weld_group_count']=len(ix)
 print(n,panel[n],flush=True)
 # Scope actual associated owner names from generator source, no fitted attachments now.
 side='l' if ' l/'in n else 'r';trims=[f'Mantle facing {side}{j}/0' for j in (0,1)]+[f'Mantle hem {side}/0',f'Broad mantle facing {side}/0']+[f'Falling tail dart {side}{j}/0'for j in range(4)]
 panel[n]['actual_named_trim_roster']=[{'name':nm,'V':len(g.array(sur[nm][1]['attributes']['POSITION'])),'T':len(g.triangles(nm,sur[nm][1]))}for nm in trims]
# Actual source rest and one predeclared development motion frame only. Source-native operator may fail clean rest.
phys={};owners=['Bare leg l/0','Bare leg r/0','Linen shorts panel l/0','Linen shorts panel r/0','Bodice - eight panel stays/0','Shoulders and nape/0','Bishop sleeve l/0','Bishop sleeve r/0','Open mantle panel r/0']
for time in (0.,1.25):
 parts={q.name:q for q in g.parts(clip='Cloth turn and rest',time=time)}
 n=pan[0];po=parts[n];ix,inv=weld_pos(g.array(sur[n][1]['attributes']['POSITION']));Q=po.points[ix];F=inv[po.triangles];sameerr=float(np.max(np.linalg.norm(Q[inv]-po.points,axis=1))*1000)
 selfc=len(exact(Q,F,np.ones(len(F),bool)));counts={}
 for nm in owners:
  q=parts[nm];T=q.points[q.triangles];sel=((T.max(1)>=Q.min(0))&(T.min(1)<=Q.max(0))).all(1)
  counts[nm]=len(cross_exact(Q,F,q.points,q.triangles,selected_b=sel))if sel.any()else 0
 phys[str(time)]={'actual_source_panel_self':selfc,'actual_source_left_panel_cross_context':counts,'duplicate_weld_pose_difference_mm':sameerr}
 print(time,phys[str(time)],flush=True)
rep={'source_glb_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'source_actual_clip':'Cloth turn and rest','source_duration_s':5,'mid_grid_source_code':'exact original Patterns.surface/shell 35x32, front + flipped thick back + rim; existing actual model, no synthetic or new model','panels':panel,'source_only_native_dev_contact':phys,'source_qualification_scope':'Original actual source rest and one development native frame, no fit or simulation or held acquisition. Source attached decoration is declared, not labeled collision-free.'}
(D/'source-cloth-qualification.json').write_text(json.dumps(rep,indent=2)+'\n')
