from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent;read=lambda p:json.loads((D/p).read_text());sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
k=read('source-scout.json')
res={'question':'actual projected marker observability: same pose camera diversity vs articulated pose diversity, same 6 scalar observations per common marker','status':'qualification STOP — no fit/candidate/held, method untested','sourceSHA256':k['source_sha256'],'initial_knee_source_limitation':{'geometry_selected_raw_vertices':k['actual_geometry_only_75mm_axial_knee_rows'],'source_author_weights_evaluator_only':k['actual_geometry_selected_source_support_census_evaluator_only'],'source_helper_support_absent':True,'source_initial_four_static_clip_pairs':True},'sleeve_stages':[]}
for base,stage in [(D,'initial source-only'),(D/'amendment','single authorized prospective acquisition amendment')]:
 q=json.loads((base/'sleeve-source-rank-scout.json').read_text());v=json.loads((base/'sleeve-source-visibility-scout.json').read_text())
 row={'stage':stage,'physical_region_count':q['actual_fixed_geometry_roi_V'],'phases':q['actual_source_pose_phases'],'camera_yaws':q['actual_source_camera_yaws'],'A_rank_hist':q['A_same_time_rank_histogram'],'B_rank_hist':q['B_varied_time_rank_histogram'],'all_source_B_median_smallest_singular_value':q['B_smallest_singular_value_roi_quantiles_px_per_weight'][2],'actual_visible_markers_per_view':[x['actual_visibility'].get('actual_visible',0)for x in v['source_scout_5_unique_combinations']],'common_visible_physical_ids':v['all5_common_visible_marker_count'],'common_A_rank_hist':v['common_visible_actual_A_rank_hist'],'common_B_rank_hist':v['common_visible_actual_B_rank_hist'],'common_B_sigma_quantiles':v['B_min_sigma_common_visible_quantiles'],'common_B_condition_quantiles':v['B_condition_common_visible_quantiles'],'actual_visibility_elapsed_s':v['elapsed_s'],'status':'STOP','rank_receipt_SHA':sha(base/'sleeve-source-rank-scout.json'),'visibility_receipt_SHA':sha(base/'sleeve-source-visibility-scout.json'),'actual_source_board_SHA':sha(base/'source-visible-marker-board.jpg')}
 if base!=D:
  row['prospective_amendment_prefreeze_sha256']=sha(base/'prereg.sha256')
  row['prelocked_gate']={'common_count_ge40':row['common_visible_physical_ids']>=40,'common_B_rank4_all':row['common_B_rank_hist'][-1]==row['common_visible_physical_ids'] and row['common_visible_physical_ids']>0,'common_B_median_sigma_min_ge2':bool(row['common_B_sigma_quantiles']and row['common_B_sigma_quantiles'][2]>=2)}
 assert row['common_visible_physical_ids']<40
 res['sleeve_stages'].append(row)
(D/'RESULT.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
