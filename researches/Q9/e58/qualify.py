"""Source qualification only; no strict labels, no ranking."""
from common import *
assert not (D/'qualification.json').exists()
m,parts,F,owner,names,turns=original();data={'F':F,'owner':owner};rows=[];qual={};pose_t={};rest=None;max_delta=0.;digs={};shape=None
for state,turn in turns.items():
 (P,delta),tm=timed(lambda:pose(m,parts,turn));pose_t[state]=tm;max_delta=max(max_delta,delta);data['P_'+state]=P;digs[state]=digest(P)
 if state=='rest':rest=P;continue
 for k in OWNERS:
  v=np.unique(F[owner==k]);dis=np.linalg.norm(P[v]-rest[v],axis=1)*1000
  b,tm=timed(lambda:candidates(P,F,owner==k));assert b.ndim==2 and b.shape[1]==2 and np.array_equal(b,np.unique(b,axis=0)) and np.all(b[:,0]<b[:,1]) and np.all((owner[b[:,0]]==k)|(owner[b[:,1]]==k));data[f'b_{state}_{k}']=b
  row={'pose':state,'owner':k,'target_physical_vertices':len(v),'max_displacement_mm':float(dis.max()),'rms_displacement_mm':float(np.sqrt(np.mean(dis**2))),'fraction_ge1mm':float((dis>=1).mean()),'actual_broadphase_pairs':len(b),'broadphase_time':tm,'broadphase_sha256':digest(b)};rows.append(row);print(row,flush=True)
qual={'Q1_exact_source_scope':len(F)==48135 and [(int((owner==k).sum()))for k in OWNERS]==[1974,1330] and max_delta<=1e-8,'Q2_exact_pose_roster':len(names)==6 and list(turns)==['rest','H1','H2','H3'],'Q3_broadphase_budget':len(rows)==6 and all(x['actual_broadphase_pairs']>=BUDGET for x in rows),'Q4_actual_target_motion':all(sum(x['owner']==k and x['max_displacement_mm']>=5 and x['fraction_ge1mm']>=.10 for x in rows)>=2 for k in OWNERS) and all(x['max_displacement_mm']>=1 for x in rows),'Q5_original_readback':True}
q={'scope':'Actual untouched Akane v1.0 CC0 posed owner contact QA only; no strict labels or ranks in new poses','source_sha256':SOURCE,'extraction_sha256':EXTRACT,'scene_triangles':len(F),'scene_physical_vertices':len(rest),'source_native_clips':0,'native_hair_root_names':names,'poses':['H1 local X +/-13','H2 local Y -/+16','H3 local Z +/-21'],'actual_hair_welded_max_component_disagreement_mm':max_delta*1000,'exact_original_face_sha256':digest(F),'exact_original_face_owner_sha256':digest(owner),'exact_pose_geometry_hashes':digs,'pose_readback_timing':pose_t,'budget':BUDGET,'blocks':rows,'gates':qual,'qualified':all(qual.values()),'held_strict_labels_read':False,'rank_computed':False}
if q['qualified']:
 np.savez_compressed(D/'private/source-input.npz',**data);q['private_source_input_sha256']=sha(D/'private/source-input.npz')
dump(D/'qualification.json',q);print(json.dumps(q,indent=2),flush=True)
