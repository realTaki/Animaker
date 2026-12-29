import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,linprog
ROOT=Path(os.environ['ANIMAKE_REPO'])
sys.path.insert(0,str(ROOT))
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import triangulate_track,projection_jacobian,pixel_ray
A=Path(__file__).parent
d=json.loads((A/'observations.json').read_text())
fs=d['roster']; nf=len(fs); obs={int(k):{a:None if b is None else np.array(b,float) for a,b in v.items()} for k,v in d['points'].items()}
labels=[k for k,v in d['labels'].items() if v['kind']=='camera_fit']
sp=d['camera_assumptions']; a0=np.array(sp['yaw_initial'],float); alo=np.array(sp['yaw_lower'],float)[1:]; ahi=np.array(sp['yaw_upper'],float)[1:]
sl,sh=sp['scale_bounds']
g=sp['physical_gauge']; mpp=(g['sheet_front_pupils_x'][1]-g['sheet_front_pupils_x'][0])*g['sheet_m_per_px']/(obs[239]['near_pupil'][0]-obs[239]['far_pupil'][0])
npupil=np.array([(obs[239]['near_pupil'][0]-obs[239]['far_pupil'][0])*mpp/2,g['role_eye_world_y'],g['role_eye_world_z_approx']])
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fit(keys, variant=0):
    # Shape is expressed in front image pixels relative to visible near-pupil anchor.
    # That anchor fixes per-view translation and world origin; its reading uncertainty enters each weight.
    rows=[(i,k,obs[f][k]-obs[f]['near_pupil'],np.hypot(d['labels'][k]['sigma_px'],d['labels']['near_pupil']['sigma_px'])) for i,f in enumerate(fs) for k in keys if obs[f][k] is not None]
    starts=np.clip(a0[1:]*(1+variant*.1),alo+1e-4,ahi-1e-4)
    initial=[]
    for k in keys:
        X=obs[239][k][0]-obs[239]['near_pupil'][0];Y=-(obs[239][k][1]-obs[239]['near_pupil'][1])
        vis=[i for i,f in enumerate(fs) if obs[f][k] is not None and i>0][-1]; theta=np.deg2rad(a0[vis])
        Z=(X*np.cos(theta)-(obs[fs[vis]][k][0]-obs[fs[vis]]['near_pupil'][0]))/np.sin(theta)
        initial.extend([X,Y,Z])
    x0=np.r_[starts,np.zeros(nf-1),initial]
    lo=np.r_[alo,np.full(nf-1,np.log(sl)),np.full(len(keys)*3,-np.inf)]; hi=np.r_[ahi,np.full(nf-1,np.log(sh)),np.full(len(keys)*3,np.inf)]
    idx={k:j for j,k in enumerate(keys)}
    def evaluate(x,weighted=True):
        angles=np.r_[0,x[:nf-1]];scale=np.exp(np.r_[0,x[nf-1:2*(nf-1)]])
        X=x[2*(nf-1):].reshape(-1,3)
        out=[]
        for i,k,target,sigma in rows:
            co,si=np.cos(np.deg2rad(angles[i])),np.sin(np.deg2rad(angles[i])); p=X[idx[k]]
            delta=scale[i]*np.array([co*p[0]-si*p[2],-p[1]])-target
            out.extend(delta/sigma if weighted else delta)
        return out
    start=time.monotonic()
    sol=least_squares(evaluate,x0,bounds=(lo,hi),x_scale='jac',max_nfev=150,loss='soft_l1',f_scale=2.)
    angle=np.r_[0,sol.x[:nf-1]];scale=np.exp(np.r_[0,sol.x[nf-1:2*(nf-1)]])
    rr=np.array(evaluate(sol.x,False)).reshape(-1,2); norm=np.linalg.norm(rr,axis=1)
    out={'keys':keys,'variant':variant,'yaw_deg':angle.tolist(),'relative_scale':scale.tolist(),'rms_px':float(np.sqrt(np.mean(norm**2))),'max_error_px':float(norm.max()),'monotone':bool(np.all(np.diff(angle)>0)),'nfev':sol.nfev,'success':bool(sol.success),'wall_s':time.monotonic()-start,'fit_rows':[{'frame':fs[i],'label':k,'residual_px':r.tolist(),'norm_px':float(n)} for (i,k,_,_),r,n in zip(rows,rr,norm)],'bound_hits':{'yaw':[(fs[i+1],float(v)) for i,v in enumerate(angle[1:]) if min(v-alo[i],ahi[i]-v)<.001],'scale':[(fs[i],float(v)) for i,v in enumerate(scale) if min(v-sl,sh-v)<1e-5]}}
    # finite differences of *ordinary unweighted* residual expressed in radians/log-scale/front pixels
    # Report rank and condition under named parameter units; no camera truth implied.
    z=sol.x.copy(); deriv=[]
    for j in range(len(z)):
        step=1e-4; xp=z.copy();xm=z.copy();xp[j]+=step;xm[j]-=step
        v=(np.asarray(evaluate(xp,False))-np.asarray(evaluate(xm,False)))/(2*step)
        if j<nf-1:v*=180/np.pi
        deriv.append(v)
    singular=np.linalg.svd(np.array(deriv).T,compute_uv=False);out['data_rank']=int(np.linalg.matrix_rank(np.array(deriv).T));out['parameter_count']=len(z);out['data_condition_named_units']=float(singular[0]/singular[-1]);out['shape_relative_front_pixels']={k:sol.x[2*(nf-1):].reshape(-1,3)[j].tolist() for j,k in enumerate(keys)}
    return out
def cameras(fit):
    ans={}
    for f,yaw,scl in zip(fs,fit['yaw_deg'],fit['relative_scale']):
        ppm=scl/mpp
        C=Camera(npupil,720/ppm,yaw=yaw,size=(720,560))
        px,py=obs[f]['near_pupil']
        C.target=npupil-C.axes[0]*(px-280)/ppm+C.axes[1]*(py-360)/ppm
        ans[f]=C
        assert np.max(np.abs(projection_jacobian(C,npupil)[0]-obs[f]['near_pupil']))<1e-8
    return ans
def triang(label,cams,fitfs):
    rows=[{'view_id':str(f),'camera':cams[f],'visibility':'visible' if f in fitfs and obs[f][label] is not None else 'unknown','xy':obs[f][label],'sigma_px':np.hypot(d['labels'][label]['sigma_px'],d['labels']['near_pupil']['sigma_px'])} for f in fs]
    return triangulate_track(rows,min_angle_deg=20,max_condition=20,max_rms_px=5,max_error_px=8,min_views=3)
def observed(label,cam,k):
    # Read-only calibrated projection, not a fitting stage.
    return [{'frame':f,'xy_observed':obs[f][label].tolist(),'xy_projected':projection_jacobian(cam[f],k)[0].tolist(),'distance_px':float(np.linalg.norm(projection_jacobian(cam[f],k)[0]-obs[f][label]))} for f in fs if obs[f][label] is not None]
def lpbox(cams,label,fitfs,tol):
    # Orthographic general linear band only, not the perspective visual cone operator.
    # An isolated full lock mask is not available; a point tolerance rectangle is legitimate.
    A=[]; b=[]
    for f in fitfs:
        px,j,_=projection_jacobian(cams[f],np.zeros(3))
        t=obs[f][label]-px
        A.extend(j);b.extend(t+tol);A.extend(-j);b.extend(-t+tol)
    bounds=[]
    for k in range(3):
        v=np.eye(3)[k];lo=linprog(v,A_ub=A,b_ub=b,bounds=[(None,None)]*3,method='highs');hi=linprog(-v,A_ub=A,b_ub=b,bounds=[(None,None)]*3,method='highs')
        if not lo.success or not hi.success:return {'status':'infeasible/unbounded','box_world_m':None}
        bounds.append([float(lo.fun),float(-hi.fun)])
    return {'status':'feasible','box_world_m':bounds,'pixel_tolerance':tol}
t=time.monotonic()
# Declared source-camera model, compare initializations only for identifiability; nominal result variant 0, not selected by hair.
fits=[fit(labels,v) for v in (0,-1,1)]
nom=fits[0]; c=cameras(nom)
loo=[fit([k for k in labels if k!=omit])|{'omitted_label':omit} for omit in labels]
# Full omitted-tragus track: train first+mid+last (min_views=3) and check four other actual frames.
# Important: original plan written first+last; keep that primary two-view diagnostic using explicitly lower min_views=2.
def check_ear(cams):
    rows=[{'view_id':str(f),'camera':cams[f],'visibility':'visible' if f in [239,329] else 'unknown','xy':obs[f]['near_tragus_concha_junction'],'sigma_px':np.hypot(4.,2.)} for f in fs]
    tr=triangulate_track(rows,min_angle_deg=20,max_condition=20,max_rms_px=5,max_error_px=8,min_views=2)
    return {'fit':tr,'all_rows':observed('near_tragus_concha_junction',cams,tr['xyz']) if tr['status']=='accepted' else []}
ear=check_ear(c)
train=[f for f in fs if f not in [299,319]]
tip=triang('hair_tip',c,train); tipall=triang('hair_tip',c,fs)
sens=[]
for q in fits+loo:
    cc=cameras(q); rr=triang('hair_tip',cc,train); ee=check_ear(cc)
    sens.append({'camera_fit_labels':q['keys'],'omitted_label':q.get('omitted_label'),'variant':q['variant'],'yaw_deg':q['yaw_deg'],'scale':q['relative_scale'],'camera_fit_rms_px':q['rms_px'],'camera_max_px':q['max_error_px'],'monotone':q['monotone'],'hair_tip':rr,'ear_check_max_px':max((x['distance_px'] for x in ee['all_rows'] if x['frame'] not in [239,329]),default=None),'band':lpbox(cc,'hair_tip',train,8)})
# Existing role spatial rail is read *only now* for diagnosis, never camera-shape fit.
W=Path(os.environ['ANIMAKE_WILLOW_ROLE_WORK']); r=W/'run/spatial-rails-v4c.json'; rd=json.loads(r.read_text()); lock=next(x for x in rd['lock_spatial_rails'] if x['name']=='Cheek curl | viewer-right flared hook')
known=np.mean([lock['left'][-1],lock['right'][-1]],axis=0)
result={'scope':'Conditional point/pose qualification on actual source, not ground truth or reconstructed lock. Source-only approximate yaw and scale, metric role gauge conditional. No target mesh in estimate. No perspective interval or optical flow evaluation because camera is not known and isolated full lock masks unavailable.','observation_sha256':sha(A/'observations.json'),'source_roster_sha256':sha(A/'source-roster.json'),'source_video_sha256':sha(ROOT/'tasks/willow/inputs/turntables/willow-gemini-turntable-silent.mp4'),'source_trace_sha256':sha(W/'run/source-traced-rails-v4c.json'),'authored_rail_sha256':sha(r),'existing_tools':{p:sha(ROOT/p) for p in ('base/fit/calibrated_measurements.py','base/qa/render_views.py')},'conditional_m_per_front_px':mpp,'near_pupil_world_gauge_m':npupil.tolist(),'nominal_camera_fit':nom,'other_initializations':fits[1:],'leave_one_label_out':loo,'cameras':{str(f):C.describe() for f,C in c.items()},'independent_ear_check':ear,'tip_train_frames':train,'tip_held_frames':[299,319],'tip_nominal':tip,'tip_all':tipall,'tip_actual_reprojections':observed('hair_tip',c,tip['xyz']) if tip['status']=='accepted' else [],'tip_conditional_8px_train_box':lpbox(c,'hair_tip',train,8),'camera_sensitivity':sens,'authored_inferred_tip_diagnostic':{'center_world_m':known.tolist(),'old_role_nominal_source_projection':observed('hair_tip',c,known),'source_sheet_note':'V4c front observed last rail pair [410,204]/[411,205], profile x166 read as approximate. Native host used for depth/clearance before current analysis. Comparison gauge only not source true geometry.'},'wall_seconds':time.monotonic()-t}
(A/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'camera':{k:nom[k] for k in ('yaw_deg','relative_scale','rms_px','max_error_px','monotone','bound_hits','data_rank','parameter_count','data_condition_named_units')},'ear':{ 'status':ear['fit']['status'],'checks':[(r['frame'],round(r['distance_px'],2)) for r in ear['all_rows']]},'tip':{k:tip.get(k) for k in ('status','reason','xyz','weighted_rms_px','max_error_px','nominal_std_world','data_condition')},'held':[(r['frame'],round(r['distance_px'],2)) for r in result['tip_actual_reprojections']],'interval':result['tip_conditional_8px_train_box'],'sensitivity':[(q['omitted_label'],q['variant'],q['monotone'],q['hair_tip'].get('xyz'),q['ear_check_max_px']) for q in sens],'authored':known.tolist(),'wall':result['wall_seconds']},indent=2))
