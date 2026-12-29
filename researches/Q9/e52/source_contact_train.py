"""Actual CC0 existing source diagnostic rest and Bend60 (peak) on traced native single-wall patch.
No candidate stations or held diagnosis. Uses audited source-native helper from prior e3.
"""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
D=Path(__file__).resolve().parent;O=Path('${ANIMAKE_Q9_E3_ORIGINAL_STUDY}');C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(O));sys.path.insert(0,str(C/'base/qa'))
from source_native import skin_matrices,deform,POSES
from strict_crossing_gate import exact,cross_exact
s=np.load(D/'private-akane-distal-grid.npz');a=np.load(O/'private/native-evaluator-source.npz');rig=(a['bones'],a['bind'],a['parent'])
names=['C_armcover','SiroinoSotai_PC','C_inner','C_jacket'];m={n:{k:a[n+'_'+k]for k in ['P','F','J','W','UV','N','ids','source_tri_ids']}for n in names}
g=m['C_armcover'];patch=s['original_quad_ids'];selected=np.isin(g['source_tri_ids']//2,patch.ravel());assert selected.sum()==512
src=g['F'][selected];grid=s['native_local_grid'];E=np.unique(np.sort(np.vstack([src[:,[0,1]],src[:,[1,2]],src[:,[2,0]]]),axis=1),axis=0);L0=np.linalg.norm(g['P'][E[:,0]]-g['P'][E[:,1]],axis=1)
roster=[('rest',{}),('Bend60_peak',POSES['Bend60'])]
out=[];origpairs=[];st=time.monotonic()
for label,change in roster:
 M=skin_matrices(rig,change);P={n:deform(v,M)for n,v in m.items()};x=P['C_armcover'];L1=np.linalg.norm(x[E[:,0]]-x[E[:,1]],axis=1);strain=abs(L1-L0)/np.maximum(L0,1e-12)
 pp={'sleeve_self_or_complement':exact(x,g['F'],selected).tolist()}
 for n in names[1:]:pp[n]=cross_exact(x,g['F'],P[n],m[n]['F'],selected_a=selected).tolist()
 origpairs.append(pp)
 dr=np.linalg.norm((x[grid][1:-1]-.5*(x[grid][:-2]+x[grid][2:])),axis=2)*1000
 rec={'input':label,'source_native_selected_T':int(selected.sum()),'source_true_proper_pair_counts':{k:len(v)for k,v in pp.items()},'source_patch_actual_movement_max_mm':float(np.max(np.linalg.norm(x[grid]-g['P'][grid],axis=2))*1000),'source_patch_actual_edge_strain_p95':float(np.quantile(strain,.95)),'source_patch_actual_edge_strain_max':float(strain.max()),'actual_source_native_interior_row_midpoint_RMS_mm':np.sqrt(np.mean(dr*dr,axis=1)).tolist(),'actual_original_source_rest_rig_w_sum':float(np.max(abs(g['W'].sum(1)-1)))}
 out.append(rec);print(rec,flush=True)
(D/'akane-source-train-contact.json').write_text(json.dumps({'scope':'actual CC0 original normalized native source matrices and actual known source rest+existing prior diagnostic Bend60 peak. Complete original audited context including C_jacket six positive influence source rows. Not author animation/captured motion; no held, no candidate.','elapsed_s':time.monotonic()-st,'rows':out},indent=2)+'\n')
(D/'private-akane-source-train-pair-ids.json').write_text(json.dumps(origpairs,separators=(',',':'))+'\n')
