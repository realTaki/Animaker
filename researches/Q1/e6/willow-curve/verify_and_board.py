"""Post-fit exact source readback, compact control table, and actual annotated board."""
import os
from pathlib import Path
import sys,json,hashlib
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
A=Path(__file__).parent;P=Path(os.environ['ANIMAKE_Q1_E6_PRIOR_WORK']);R=Path(os.environ['ANIMAKE_REPO'])
sys.path.insert(0,str(R))
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import projection_jacobian
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((A/'observations.json').read_text());result=json.loads((A/'result.json').read_text());r=json.loads((P/'result.json').read_text());p=json.loads((P/'observations.json').read_text())
assert sha(P/'result.json')==d['prior_result_sha256']==result['prior_camera_result_sha256']
assert sha(A/'observations.json')==result['observations_sha256']
fs=d['roster'];g=result['gauge'];nom=result['camera_variants'][0]; c=nom['local_guide']; assert c['status']=='conditional_local_guide'
S={v['frame']:v for v in json.loads((P/'source-roster.json').read_text())}
for f in fs:
    frame=P/f'f{f}.png';v=cv2.imread(str(frame))
    assert v.shape==(720,560,3) and hashlib.sha256(v.tobytes()).hexdigest()==S[f]['decoded_pixels_sha256']
    assert sha(frame)==S[f]['sha256']
    assert np.allclose([r['cameras'][str(f)]['yaw_deg'],r['cameras'][str(f)]['picture_height_m']],[nom['camera_yaw_deg'][fs.index(f)],720*g['front_m_per_px']/nom['camera_scale'][fs.index(f)]],rtol=0,atol=1e-12)
points={}
for k,q in nom['points'].items():
    s=result['point_summary'][k]
    assert q['nominal_status']=='conditional_point'
    points[k]={'semantic_label':d['labels'][k],'status':'conditional_visible_point','world_m':s['nominal_xyz_world_m'],'relative_z_eye_distance_units':s['nominal_relative_z_eye_distance_units'],'nominal_box_8px_world_m':q['conditional_box']['box_world_m'],'camera_variant_union_box_world_m':s['conditional_union_box_world_m'],'gauge_sensitivity_not_CI_Z_m':s['assumed_gauge_sensitivity_Z_m_not_CI'],'held_max_px':s['nominal_held_max_px'],'variants_pass':s['point_and_held_qualification_variants'],'observations':q['actual_reprojection']}
# The previous actual tip is an endpoint, not a new independent result.
prior=r['tip_nominal']; assert np.array_equal(c['controls_world_m'][2],prior['xyz'])
assert np.array_equal(c['controls_world_m'][0],points['flared_hook_crease_free_end']['world_m'])
controls={'scope':'Same actual source and conditional eye gauge; three new independently observed visible semantic constraints and one local visible crease-to-tip quadratic. This is not full hair geometry, hidden material point correspondence, automated hair reconstruction or absolute metric truth. Source-only estimate; no role-native geometry fitted or edited.',
'gauge':g,'source_video_sha256':r['source_video_sha256'],'prior_camera_result_sha256':sha(P/'result.json'),'manual_observations_sha256':sha(A/'observations.json'),'original_frame_roster':{str(f):S[f] for f in fs},'cameras':r['cameras'],'train':d['train'],'held_tip_curve_and_mark_frames':d['held'],'points':points,'existing_prior_tip':{'status':'anchor-conditioned visible tip','world_m':prior['xyz'],'prior_qualification':'5 source frames; two held tip residual 5.28/1.09px; one camera omission abstains','frozen_prior_result_sha256':sha(P/'result.json')},'local_terminal_guide':{'status':'conditional_visible_crease_terminal_guide','family':'quadratic Bezier S(t)=(1-t)^2 P0 + 2(1-t)t P1 + t²P2, 0≤t≤1','control_world_m':c['controls_world_m'],'conditional_length_m':c['curve_length_m'],'endpoint_distance_m':c['endpoint_distance_m'],'observed_polyline_by_frame':d['visible_terminal_path']['polylines'],'held_mean_straight_rms_px':c['mean_held_straight_rms_px'],'held_mean_curve_rms_px':c['mean_held_curve_rms_px'],'per_frame_straight':c['same_endpoints_straight'],'per_frame_curve':c['quadratic'],'variants_pass':result['curve_sensitivity']['conditional_local_guide_pass_variants'],'variants_total':result['curve_sensitivity']['total_camera_variants'],'failed_variant':'near_helix_inner_apex omission: original endpoint did not qualify; no curve fit','face_gauge_limit':'Control coordinates are approximations derived from previous role eye gauge. Do not apply metric directly to a new carrier.'},
'unknowns':['actual hidden attachment/root','same material t along visible ink/edge curve interior','back rail, thickness, full lock width','absolute metric calibration of AI film','native skin/hair intersection and visual acceptance of any future role candidate','f239 small spike occluded or ambiguous'],
'usage':'Use the separate source markers and actual per-view traces as soft projection observations of named semantic visible regions. Fit the local terminal arc in same gauge (e.g. directly use quadratic as guide and regularize) only after matching actual native region; preserve neighboring separate terminal controls, width/roof/taper independently, avoid moving complete leaf by a tip displacement. Curves to sheets need independent visible rail/shape/clearance and physical contact tests. Keep unknown endpoints/rails unconstrained; no artificial exact full 3D truth.'}
passed=[a['local_guide'] for a in result['camera_variants'] if a['local_guide']['status']=='conditional_local_guide']
C_all=np.asarray([a['controls_world_m'] for a in passed])
controls['local_terminal_guide']['camera_variant_controls_world_minmax_m']=[C_all.min(axis=0).tolist(),C_all.max(axis=0).tolist()]
controls['local_terminal_guide']['camera_variant_length_minmax_m']=[min(a['curve_length_m'] for a in passed),max(a['curve_length_m'] for a in passed)]
controls['local_terminal_guide']['camera_variant_scope']='3 initializations and 6 leave-one-face-label-out variants, not independent source acquisitions; common approximate gauge'
(A/'control-table.json').write_text(json.dumps(controls,indent=2)+'\n')
# Board: seven actual source crops, plus short visible curve enlargement.
def font(s,b=False):
    try:return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold' if b else 'Regular')+'.otf',s)
    except:return ImageFont.load_default(size=s)
tilew,tileh=416,337; margin=20;gap=6;top=109
board=Image.new('RGB',(margin*2+4*tilew+3*gap,top+tileh*2+78),(249,249,246));D=ImageDraw.Draw(board)
D.text((margin,10),'Willow actual source: three new visible controls + one local terminal guide',font=font(32,True),fill='#19232c')
D.text((margin,51),'● cyan: temple blade   ● orange: ear spike   ● pink: crease start   ✦ yellow: prior tip     Cross = actual source, ring = projected point',font=font(18),fill='#34444c')
D.text((margin,77),'Bottom zoom: orange source path / gray straight same endpoints / green fitted quadratic. Fit 5 views; held source feature/curve only at f299, f319.',font=font(18),fill='#34444c')
colors={'flared_hook_crease_free_end':'#d429a4','temple_front_blade_tip':'#079ebc','ear_front_small_spike_tip':'#e98410'}
tt=np.linspace(0,1,101)[:,None];C=np.asarray(c['controls_world_m']); Q=(1-tt)**2*C[0]+2*tt*(1-tt)*C[1]+tt**2*C[2]; straight=(1-tt)*C[0]+tt*C[2]
for i,f in enumerate(fs):
    tx=margin+(i%4)*(tilew+gap);ty=top+(i//4)*tileh
    camd=r['cameras'][str(f)];cam=Camera(camd['target_m'],camd['picture_height_m'],yaw=camd['yaw_deg'],size=(720,560))
    im=Image.open(P/f'f{f}.png').convert('RGB')
    box=(0,250,560,427);base=im.crop(box).resize((tilew,132))
    board.paste(base,(tx,ty+28));dd=ImageDraw.Draw(board)
    dd.rectangle((tx,ty,tx+tilew,ty+27),fill='#315153' if f in d['held'] else '#e1e8e6')
    dd.text((tx+6,ty+4),f"f{f} · {camd['yaw_deg']:.1f}° · {'HOLDOUT' if f in d['held'] else 'FIT'}",font=font(17,True),fill='white' if f in d['held'] else '#294245')
    def fullpt(z):return tx+(z[0]-box[0])*tilew/(box[2]-box[0]),ty+28+(z[1]-box[1])*132/(box[3]-box[1])
    def cross_at(x,y,col,r=5):dd.line((x-r,y,x+r,y),fill=col,width=2);dd.line((x,y-r,x,y+r),fill=col,width=2)
    for k,z in d['positions'][str(f)].items():
        if z is None:continue
        x,y=fullpt(z);cross_at(x,y,colors[k])
        q=projection_jacobian(cam,points[k]['world_m'])[0];x,y=fullpt(q);dd.ellipse((x-4,y-4,x+4,y+4),outline=colors[k],width=2)
    tip=p['points'][str(f)]['hair_tip'];x,y=fullpt(tip);cross_at(x,y,'#ffe03d',6)
    xp=projection_jacobian(cam,C[-1])[0];x,y=fullpt(xp);dd.ellipse((x-5,y-5,x+5,y+5),outline='#ffe03d',width=2)
    if d['positions'][str(f)]['ear_front_small_spike_tip'] is None:
        dd.text((tx+5,ty+141),'ear spike: occluded / abstain',font=font(13),fill='#935a14')
    line=np.asarray(d['visible_terminal_path']['polylines'][str(f)])
    B=np.asarray([line.min(axis=0),line.max(axis=0)])
    x0=int(max(0,np.floor(B[0,0]-14)));x1=int(min(560,np.ceil(B[1,0]+14)))
    y0=int(np.floor(B[0,1]-15));y1=int(np.ceil(B[1,1]+15))
    crop=im.crop((x0,y0,x1,y1))
    s=min((tilew-8)/crop.width,132/crop.height); iw=int(crop.width*s);ih=int(crop.height*s)
    sx=tx+(tilew-iw)//2;sy=ty+163+(132-ih)//2
    board.paste(crop.resize((iw,ih)),(sx,sy));dd=ImageDraw.Draw(board)
    def mappt(z):return sx+(z[0]-x0)*iw/(x1-x0),sy+(z[1]-y0)*ih/(y1-y0)
    def draw_path(points,col,width):dd.line([mappt(z) for z in points],fill=col,width=width)
    x=projection_jacobian(cam,straight)[0];draw_path(x,'#777f88',2)
    draw_path(line,'#ee8b1c',4)
    x=projection_jacobian(cam,Q)[0];draw_path(x,'#219741',3)
    for z,col in [(line[0],'#d429a4'),(line[-1],'#ffe03d')]:
        x,y=mappt(z);cross_at(x,y,col,6)
    a=c['same_endpoints_straight'][i]['rms_px'];b=c['quadratic'][i]['rms_px']
    dd.text((tx+7,ty+298),f"curve RMS {a:.2f} → {b:.2f}px",font=font(17,True),fill='#2b4342')
    dd.text((tx+7,ty+319),f"new visible points: {2 if f==239 else 3}; distinct semantic marks",font=font(14),fill='#526360')
# summary tile
tx=margin+3*(tilew+gap);ty=top+tileh;D.rectangle((tx,ty,tx+tilew,ty+tileh-5),fill='#eaf2ef');rows=['Actual local 3D quadratic guide', 'All 3 points: 9/9 camera variants', 'Held point max: 2.06 / 3.32 / 1.87px', 'Same endpoints, 2 unseen-by-fit paths:', 'Straight 7.81px → quadratic 1.02px', 'Held f299 1.40px / f319 0.64px', 'Curve 8/9 variants; one abstains', '41.5mm conditional gauge path length', 'A visible ink-to-tip arc, not full lock', 'Unknown: root, width, thickness, back', 'No geometric model or sheet fitted']
for i,z in enumerate(rows):D.text((tx+12,ty+12+i*27),z,font=font(21 if i==0 else 17,i==0),fill='#2c4c42')
D.text((margin,top+2*tileh+10),'Source-only cameras reused, no native mesh fit or edit. Point/curve geometry conditional on assumed eye scale, orientation and depth origin.',font=font(19),fill='#263b3c')
D.text((margin,top+2*tileh+39),'One reader, actual same video. Internal projected curve samples are not asserted to be matching material points. f239 spike omitted.',font=font(18),fill='#263b3c')
board.save(A/'actual-local-source-curve-board.jpg',quality=95)
print('source exact7/7; camera gauge exact; previous tip and new point endpoints exact. board and control table written')
