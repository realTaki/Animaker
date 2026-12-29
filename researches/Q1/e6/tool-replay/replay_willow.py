"""Actual source-only Willow local curve parity, private inputs remain external."""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--tool-root',type=Path,default=Path(__file__).resolve().parent/'candidate')
p.add_argument('--prior',type=Path,required=True)
p.add_argument('--study',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--source-video',type=Path,help='Optional exact original source verification')
p.add_argument('--verify-crops',action='store_true',help='Verify actual seven prior decoded crops; no new inference')
a=p.parse_args()
sys.path[:0]=[str(a.tool_root),str(a.repo)]
from base.qa.render_views import Camera
from base.fit.projected_curve_fit import fit_projected_quadratic
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def checked(path,h):
    got=sha(path);assert got==h,(path,got,h)
    return json.loads(path.read_text())
prior=checked(a.prior/'result.json','b4eccd55c5083f51e35557f109dd1fea7670591d8bdee11ae6a6ff76493f3438')
prior_o=checked(a.prior/'observations.json','04058dda898a7685755e7a8f505f3e3f56cb4854acabfa4611f98e8a6c8272dd')
obs=checked(a.study/'observations.json','cbc43a0cc18652380bc57e29bb7b7bdf5ede92dac36692b56093408673311f50')
original=checked(a.study/'result.json','0cb82f2bdee6ca48a503375afc27ff37b22d6d301e168b6b5dbfdd49799760ed')
assert prior['source_video_sha256']==original['source_video_sha256']
source_check={'verified_video':False,'verified_crop_bytes':0,'verified_decoded_crops':0}
if a.source_video:
    assert sha(a.source_video)==prior['source_video_sha256']
    source_check['verified_video']=True
if a.verify_crops:
    import cv2
    sr=checked(a.prior/'source-roster.json','b50f5a581526c365a2210b839a34b0eb71de126593fc25a354a5a7f7bbaa355e')
    roster={x['frame']:x for x in sr}
    for f in obs['roster']:
        path=a.prior/f'f{f}.png'
        assert sha(path)==roster[f]['sha256']
        img=cv2.imread(str(path));assert img.shape==(720,560,3)
        assert hashlib.sha256(img.tobytes()).hexdigest()==roster[f]['decoded_pixels_sha256']
        source_check['verified_crop_bytes']+=1
        source_check['verified_decoded_crops']+=1
fs=obs['roster'];g=np.array(prior['near_pupil_world_gauge_m']);mpp=prior['conditional_m_per_front_px']
out=[]
assert len(original['camera_variants'])==len(prior['camera_sensitivity'])==9
for cv,old in zip(prior['camera_sensitivity'],original['camera_variants']):
    assert cv['variant']==old['variant'] and cv.get('omitted_label')==old.get('omitted_label')
    assert cv['yaw_deg']==old['camera_yaw_deg'] and cv['scale']==old['camera_scale']
    views=[]
    for f,yaw,scl in zip(fs,cv['yaw_deg'],cv['scale']):
        ppm=scl/mpp; cam=Camera(g,720/ppm,yaw=yaw,size=(720,560))
        px,py=prior_o['points'][str(f)]['near_pupil'];cam.target=g-cam.axes[0]*(px-280)/ppm+cam.axes[1]*(py-360)/ppm
        role='train' if f in obs['train'] else 'held'
        views.append({'view_id':str(f),'role':role,'visibility':'visible','camera':cam,
                      'polyline_px':obs['visible_terminal_path']['polylines'][str(f)],'sigma_px':None})
    st=old['points']['flared_hook_crease_free_end']['triangulation'];tip=cv['hair_tip']
    rec=fit_projected_quadratic(views,st,tip,control_offset_limit_m=.020,
        min_train_views=3,min_held_views=2,min_ray_angle_deg=20,endpoint_max_px=8,max_data_condition=50,
        max_held_rms_px=5,max_held_p95_px=8,min_held_relative_gain=.1,
        arc_samples=40,curve_samples=65,max_nfev=120)
    oldcurve=old['local_guide']
    accepted=oldcurve['status']=='conditional_local_guide'
    row={'variant':cv['variant'],'omitted_label':cv.get('omitted_label'),'old_status':oldcurve['status'],'new_status':rec['status'],'new_reason':rec['reason']}
    assert (rec['status']=='accepted')==accepted,row
    if accepted:
        row['controls_max_abs_m']=float(np.max(np.abs(np.asarray(rec['controls_world_m'])-np.asarray(oldcurve['controls_world_m']))))
        row['curve_length_delta_m']=abs(rec['curve_length_m']-oldcurve['curve_length_m'])
        row['held_mean_rms_delta_px']=abs(rec['mean_held_curve_rms_px']-oldcurve['mean_held_curve_rms_px'])
        row['held_gain_delta']=abs(rec['held_mean_rms_relative_gain']-oldcurve['gates']['held_mean_rms_relative_gain'])
        row['straight_curve_metrics_max_delta_px']=max(
            abs(new[mode][stat]-oldr[stat])
            for new,orig_s,orig_q in zip(rec['rows'],oldcurve['same_endpoints_straight'],oldcurve['quadratic'])
            for mode,oldr in [('straight',orig_s),('quadratic',orig_q)]
            for stat in ('rms_px','p95_px','max_px'))
        row['old_rank']=oldcurve['jacobian_rank'];row['new_rank']=rec['data_rank']
        row['old_condition']=oldcurve['jacobian_condition_m_params'];row['new_condition']=rec['data_condition']
        row['nfev_old_new']=[oldcurve['nfev'],rec['nfev']]
        row['condition_delta']=abs(row['old_condition']-row['new_condition'])
        row['evaluations_exact']=oldcurve['nfev']==rec['nfev']
        row['new_extra_gate']={'acute_ray_angle_deg':rec['max_acute_ray_angle_deg'],'endpoint_max_px':max(max(q['endpoint_errors_px']) for q in rec['rows']),'data_condition':rec['data_condition']}
        assert row['controls_max_abs_m'] < 1e-8 and row['straight_curve_metrics_max_delta_px']<1e-3,row
        assert row['old_rank']==row['new_rank']==3
    else:
        assert rec['reason']=='unqualified_endpoint' and 'controls_world_m' not in rec and 'diagnostic_candidate_controls_world_m' not in rec
    out.append(row)
report={'scope':'Actual historical Willow source curve parity at fixed recorded camera, source path observations, and accepted source-only endpoint receipts. No camera or point refit, native model, new source acquisition, or shape edit. Nine camera sensitivity variants = 3 initializations and 6 leave-one-anchor-out, not independent cases. New optional observability and ordered endpoint guards measured separately, do not replace historical gates.',
'source_video_sha256':prior['source_video_sha256'],'source_actual_readback':source_check,'source_observations_sha256':sha(a.study/'observations.json'),
'prior_camera_result_sha256':sha(a.prior/'result.json'),'old_curve_result_sha256':sha(a.study/'result.json'),
'tool_sha256':sha(a.tool_root/'base/fit/projected_curve_fit.py'),'cases':out,
'statuses_exact':True,'cases_accepted':sum(x['new_status']=='accepted' for x in out),
'cases_abstain':sum(x['new_status']!='accepted' for x in out)}
applied=[x for x in out if x['new_status']=='accepted']
report['max_absolute_deltas']={k:max(x[k] for x in applied) for k in ('controls_max_abs_m','curve_length_delta_m','held_mean_rms_delta_px','held_gain_delta','straight_curve_metrics_max_delta_px','condition_delta')}
report['all_applicable_numerical_values_exact']=all(x==0 for x in report['max_absolute_deltas'].values()) and all(x['evaluations_exact'] for x in applied)
a.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
