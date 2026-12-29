"""Frozen actual E66 held native geometry and exact source-relative proper pairs; no shape truth."""
from qualify import *
from source_mechanism import matpoints,roll
from equivalent_batched_crossing import exact_batch
from export_native import NAME
from copy import deepcopy
def stats(a):return {'mean':float(np.mean(a)),'p95':float(np.quantile(a,.95)),'max':float(np.max(a))}
def ar(P,F):
 t=P[F];return np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
def local(p,m):return p@m[:3,:3].T+m[:3,3]
def main():
 start=time.monotonic();s=Source();l=json.loads((D/'private-source-loops.json').read_text())
 gs={a:PosedGLB(D/f'private-{a}.glb')for a in 'AB'}
 base_ar=ar(s.P,s.F);affected=(s.hw[s.ix]>0);faces=affected[s.F].any(1)
 e=np.unique(np.sort(np.concatenate([s.F[:,[0,1]],s.F[:,[1,2]],s.F[:,[2,0]]]),axis=1),axis=0);e=e[affected[e].any(1)];len0=np.linalg.norm(s.P[e[:,0]]-s.P[e[:,1]],axis=1)
 restinv=np.linalg.inv(s.world[s.r]);refs={k:local(matpoints(s.P,L),restinv)for k,L in l.items()};lv=np.r_[0,list(map(float,l)),1.];ra={k:metrics(s.P,L,s.axis)['area_mm2']for k,L in l.items()}
 old=s.g.doc;Nacc=len(old['accessors']);Nviews=len(old['bufferViews']);Nclips=len(old['animations']);rows=[];pairs_private=[];stock={a:[]for a in 'AB'};roster=[];cust={}
 for a,g in gs.items():
    d=deepcopy(g.doc);oldcopy=deepcopy(old)
    d['buffers']=deepcopy(old['buffers']);d['accessors']=d['accessors'][:Nacc];d['bufferViews']=d['bufferViews'][:Nviews];d['animations']=d['animations'][:Nclips]
    eq=d==oldcopy and g.file.bin[:len(s.g.file.bin)]==s.g.file.bin
    original_positions=float(np.max(np.linalg.norm(g.parts()[0].points-s.Praw,axis=1))*1e3)
    regress=[float(np.max(np.linalg.norm(g.parts(clip=c['name'],time=.317)[0].points-s.g.parts(clip=c['name'],time=.317)[0].points,axis=1))*1e3)for c in old['animations']]
    cust[a]={'all_original_document_except_append_equal':eq,'all_original_binary_prefix_equal':g.file.bin[:len(s.g.file.bin)]==s.g.file.bin,'exact_original_rest_world_mm':original_positions,'all_original_clip_actual_regression_world_mm':regress,'actual_added_track_targets':[{'node':g.nodes[c['target']['node']]['name'],'path':c['target']['path']}for c in g.clip(NAME)['channels']]}
 Aclip=gs['A'].clip(NAME);Bclip=gs['B'].clip(NAME)
 shared_exact=Aclip['channels']==Bclip['channels'][:-1] and Aclip['samplers']==Bclip['samplers'][:-1] and gs['B'].file.bin[:len(gs['A'].file.bin)]==gs['A'].file.bin
 for ph in HELD:
    t=float(ph*s.duration);m=s.moves(t);an,cond=s.twist(m);w=s.g.world(moved=m);expected=s.posed(m)[0];center=(w[s.r][:3,3]+w[s.w][:3,3])/2;ax=unit(w[s.w][:3,3]-w[s.r][:3,3])
    rec={'phase':ph,'time':t,'source_native_axial_deg':float(np.degrees(an)),'source_swing_twist_condition':cond,'A':{},'B':{}}
    native={};pm={};fsmall={};arms={}
    for a,g in gs.items():
       move=g._at_time(NAME,t);world=g.world(moved=move);raw=g.parts(clip=NAME,time=t)[0].points;p=raw[s.ix]
       assert np.array_equal(p[s.sid],raw)
       native[a]=raw
       inv=np.linalg.inv(world[s.r]);axis=unit(world[s.w][:3,3]-world[s.r][:3,3])
       rr={k:float(roll(local(matpoints(p,L),inv),refs[k],s.localaxis))for k,L in l.items()}
       grad=np.diff(np.r_[0,list(rr.values()),np.degrees(an)])/np.diff(lv)
       rm={k:metrics(p,L,axis)for k,L in l.items()};err=np.array([abs(x['area_mm2']/ra[k]-1)*100 for k,x in rm.items()])
       length=np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1);strain=abs(length/len0-1)*100
       ratio=ar(p,s.F)/base_ar;fsmall[a]=set(np.flatnonzero(ratio<.25));pm[a]=set(map(tuple,exact_batch(p,s.F,np.ones(len(s.F),bool))))
       helper_desired=(Rotation.from_rotvec(s.localaxis*(.5*an))*q(s.g.nodes[s.h]))
       ang=float((q(s.g.nodes[s.h]).inv()*Rotation.from_quat(move[s.h,'rotation'])).magnitude()*180/np.pi)if a=='B'else 0.
       interp=float((helper_desired.inv()*Rotation.from_quat(move[s.h,'rotation'])).magnitude()*180/np.pi)if a=='B'else None
       other_matrices=max(float(np.max(abs(world[i]-w[i])))for i in range(len(g.nodes))if i!=s.h)
       rec[a].update({'material_section_roll_deg':rr,'max_abs_roll_gradient_deg_per_forearm':float(abs(grad).max()),'mean_abs_roll_gradient_deg_per_forearm':float(abs(grad).mean()),'section_metrics':rm,'absolute_section_area_error_pct':stats(err),'edge_abs_strain_pct':stats(strain),'full_min_facet_area_ratio':float(ratio.min()),'affected_min_facet_area_ratio':float(ratio[faces].min()),'whole_strict_proper_count':len(pm[a]),'affected_strict_proper_count':sum(any(faces[k]for k in pair)for pair in pm[a]),'whole_area_ratio_lt25_count':len(fsmall[a]),'affected_area_ratio_lt25_count':int((ratio[faces]<.25).sum()),'all_unaffected_node_world_matrix_max_abs':other_matrices,'all_unaffected_raw_world_max_mm':float(np.max(np.linalg.norm(raw[s.hw==0]-expected[s.hw==0],axis=1))*1e3),'full_world_actual_source_difference_max_mm':float(np.max(np.linalg.norm(raw-expected,axis=1))*1e3),'native_helper_angle_deg':ang,'B_exact_half_twist_native_interpolation_error_deg':interp})
       stock[a].append(raw.astype('<f4'))
    rec['B']['novel_proper_ids_vs_A']=len(pm['B']-pm['A']);rec['B']['lost_proper_ids_vs_A']=len(pm['A']-pm['B']);rec['B']['new_lt25_area_faces_vs_A']=len(fsmall['B']-fsmall['A'])
    pa,pb=[native[a][s.ix][s.F]for a in 'AB'];na,nb=[np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])for x in [pa,pb]];dots=np.einsum('ij,ij->i',na,nb);rec['B']['affected_face_turn_gt90_count_vs_A']=int(((dots<=0)&faces).sum())
    pairs_private.append({'phase':ph,'A':sorted(pm['A']),'B':sorted(pm['B']),'A_lt25_faces':sorted(fsmall['A']),'B_lt25_faces':sorted(fsmall['B'])})
    rows.append(rec);roster.append({'phase':ph,'time':t,'label':f'{ph:.2f}','center':center.tolist(),'axis':ax.tolist()})
    print(ph,rec['source_native_axial_deg'],[(a,rec[a]['max_abs_roll_gradient_deg_per_forearm'],rec[a]['whole_strict_proper_count'],rec[a]['edge_abs_strain_pct']['p95'])for a in 'AB'],rec['B']['novel_proper_ids_vs_A'],flush=True)
    if time.monotonic()-start>100:raise RuntimeError('held evaluation exceeded cap')
 strong=[r for r in rows if abs(r['source_native_axial_deg'])>=35]
 ga=np.mean([r['A']['max_abs_roll_gradient_deg_per_forearm']for r in strong])if strong else None;gb=np.mean([r['B']['max_abs_roll_gradient_deg_per_forearm']for r in strong])if strong else None
 gates={
 'G1_exact_original_native_geometry_weights_pose_custody':shared_exact and all(c['all_original_document_except_append_equal'] and c['exact_original_rest_world_mm']==0 and max(c['all_original_clip_actual_regression_world_mm'])==0 for c in cust.values()) and all(r['A']['full_world_actual_source_difference_max_mm']<=.005 and r['B']['all_unaffected_raw_world_max_mm']<=.005 and r['B']['all_unaffected_node_world_matrix_max_abs']<=1e-6 for r in rows),
 'G2_actual_strong_roll_gradient_gain':len(strong)>=2 and gb<=.8*ga and ga-gb>=25 and all(r['B']['max_abs_roll_gradient_deg_per_forearm']<=r['A']['max_abs_roll_gradient_deg_per_forearm']+3 for r in rows),
 'G3_affected_mean_p95_edge_strain_noninferior':all(r['B']['edge_abs_strain_pct']['mean']<=r['A']['edge_abs_strain_pct']['mean']+1 and r['B']['edge_abs_strain_pct']['p95']<=r['A']['edge_abs_strain_pct']['p95']+2 for r in rows),
 'G4_actual_transverse_shape_and_facet_nondegradation':all(r['B']['absolute_section_area_error_pct']['mean']<=r['A']['absolute_section_area_error_pct']['mean']+2 and r['B']['absolute_section_area_error_pct']['max']<=r['A']['absolute_section_area_error_pct']['max']+3 and r['B']['new_lt25_area_faces_vs_A']==0 and r['B']['affected_face_turn_gt90_count_vs_A']==0 for r in rows),
 'G5_zero_novel_whole_body_exact_proper':all(r['B']['novel_proper_ids_vs_A']==0 for r in rows),
 'G6_native_half_twist_interpolation':all(r['source_swing_twist_condition']>.2 and r['B']['B_exact_half_twist_native_interpolation_error_deg']<=.25 for r in rows),
 }
 out={'scope':'actual source-relative native motion diagnostic, no ideal skin truth or captured/author Siroino motion; high-twist held phases may repeat existing pose values','actual_custody':cust,'A_B_common_tracks_and_prefix_exact':shared_exact,'strong_twist_held_count':len(strong),'strong_actual_mean_max_roll_gradient_deg_per_forearm':{'A':None if ga is None else float(ga),'B':None if gb is None else float(gb)},'gates_pre_live':gates,'rows':rows,'elapsed_s':time.monotonic()-start}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-held-pair-ids.json').write_text(json.dumps(pairs_private,separators=(',',':'),default=lambda v:int(v))+'\n');(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n');np.savez_compressed(D/'private-stock-expected.npz',**{a:np.asarray(x)for a,x in stock.items()});print(gates,flush=True)
if __name__=='__main__':main()
