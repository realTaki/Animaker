"""Frozen source observation qualification and local terminal curve, no mesh."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib,time,sys
import numpy as np
from scipy.optimize import least_squares,linprog
A=Path(__file__).parent
R=Path(os.environ['ANIMAKE_REPO']);sys.path.insert(0,str(R))
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import triangulate_track,projection_jacobian
P=Path(os.environ['ANIMAKE_Q1_E6_PRIOR_WORK'])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((A/'observations.json').read_text())
for f,key in [('observations.json','prior_observation_sha256'),('result.json','prior_result_sha256'),('native-terminal-receipt.json','prior_native_terminal_sha256')]:assert sha(P/f)==d[key]
r=json.loads((P/'result.json').read_text());p=json.loads((P/'observations.json').read_text())
assert r['tip_train_frames']==d['train'] and r['tip_held_frames']==d['held']
fs=d['roster'];tr=d['train'];he=d['held']; labels=list(d['labels'])
obs={int(f):{k:None if v is None else np.asarray(v,float) for k,v in rows.items()} for f,rows in d['positions'].items()}
lines={int(f):np.asarray(v,float) for f,v in d['visible_terminal_path']['polylines'].items()}
for f in fs:
 assert np.array_equal(lines[f][0],obs[f]['flared_hook_crease_free_end'])
 assert np.array_equal(lines[f][-1],p['points'][str(f)]['hair_tip'])
g=np.asarray(r['near_pupil_world_gauge_m']);mpp=r['conditional_m_per_front_px'];gauge_eye_dist_m=json.loads((P/'native-terminal-receipt.json').read_text())['interocular_gauge_m']
def cameras(v):
    cs={}
    for f,yaw,scl in zip(fs,v['yaw_deg'],v['scale']):
        ppm=scl/mpp
        cam=Camera(g,720/ppm,yaw=yaw,size=(720,560))
        px,py=p['points'][str(f)]['near_pupil']
        cam.target=g-cam.axes[0]*(px-280)/ppm+cam.axes[1]*(py-360)/ppm
        cs[f]=cam
    return cs
def point_interval(cs,k,tol):
    A=[];b=[]
    for f in tr:
        y=obs[f][k]
        if y is None:continue
        px,j,_=projection_jacobian(cs[f],np.zeros(3));v=y-px
        A.extend(j);b.extend(v+tol);A.extend(-j);b.extend(-v+tol)
    out=[]
    for k1 in range(3):
        q=np.eye(3)[k1]
        lo=linprog(q,A_ub=A,b_ub=b,bounds=[(None,None)]*3,method='highs');hi=linprog(-q,A_ub=A,b_ub=b,bounds=[(None,None)]*3,method='highs')
        if not lo.success or not hi.success:return {'status':'infeasible/unbounded','box_world_m':None}
        out.append([float(lo.fun),float(-hi.fun)])
    return {'status':'feasible','box_world_m':out,'halfwidth_px':tol}
def solve_point(cs,k):
    rows=[{'view_id':str(f),'camera':cs[f],'visibility':'visible' if f in tr and obs[f][k] is not None else 'unknown','xy':obs[f][k],'sigma_px':float(np.hypot(d['labels'][k]['sigma_px'],2.0))} for f in fs]
    z=triangulate_track(rows,**d['checks']['points']['same_prior_triangulation'])
    actual=[]
    if z['status']=='accepted':
        for f in fs:
            if obs[f][k] is None:actual.append({'frame':f,'visibility':'occluded/ambiguous','observed_px':None});continue
            y=obs[f][k];proj=projection_jacobian(cs[f],z['xyz'])[0]
            actual.append({'frame':f,'visibility':'visible','role':'held' if f in he else 'fit','observed_px':y.tolist(),'projected_px':proj.tolist(),'error_px':float(np.linalg.norm(y-proj))})
    held=[q['error_px'] for q in actual if q.get('role')=='held']
    qualified=z['status']=='accepted' and len(held)==len(he) and max(held)<=d['checks']['points']['held_max_px']
    return {'nominal_status':'conditional_point' if qualified else 'abstain','triangulation':z,'actual_reprojection':actual,'held_max_px':max(held) if held else None,'conditional_box':point_interval(cs,k,8)}
def arclength(points,n=40):
    a=np.asarray(points,float);ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
    keep=np.r_[True,np.diff(ds)>1e-10];a=a[keep];ds=ds[keep]
    if ds[-1]<1e-8:raise ValueError('collapsed projected guide')
    return np.stack([np.interp(np.linspace(0,ds[-1],n),ds,a[:,k]) for k in range(a.shape[1])],axis=1)
def distance_segments(points,poly):
    a=poly[:-1];w=poly[1:]-a;l=np.sum(w*w,axis=1);keep=l>1e-12
    a=a[keep];w=w[keep];l=l[keep]
    dif=points[:,None]-a[None];t=np.clip(np.einsum('nki,ki->nk',dif,w)/l,0,1)
    return np.linalg.norm(dif-t[:,:,None]*w[None],axis=2).min(axis=1)
tt=np.linspace(0,1,65)
def bez(a,b,c):
    return (1-tt[:,None])**2*a+2*(tt*(1-tt))[:,None]*b+tt[:,None]**2*c
def error_view(X,cam,source):
    x=projection_jacobian(cam,X)[0]
    q=arclength(x);s=arclength(source)
    return np.r_[distance_segments(q,source),distance_segments(s,x)]
def curve_one(cs,st,tip):
    if st['nominal_status']!='conditional_point' or tip.get('status')!='accepted':
        return {'status':'abstain','reason':'endpoint not qualified'}
    a=np.asarray(st['triangulation']['xyz']); c=np.asarray(tip['xyz']); midpoint=(a+c)/2
    if np.linalg.norm(a-c)<.001:return {'status':'abstain','reason':'collapsed endpoints'}
    def objective(b,evalfs):
        X=bez(a,np.asarray(b),c);return np.concatenate([error_view(X,cs[f],lines[f]) for f in evalfs])
    sol=least_squares(lambda b:objective(b,tr),midpoint,bounds=(midpoint-.02,midpoint+.02),diff_step=1e-5,x_scale=.01,max_nfev=120)
    def metrics(b):
        return [{'frame':f,'role':'held' if f in he else 'fit','rms_px':float(np.sqrt(np.mean((q:=objective(b,[f]))**2))), 'p95_px':float(np.percentile(q,95)),'max_px':float(q.max())} for f in fs]
    before=metrics(midpoint);after=metrics(sol.x)
    bh=[q for q in before if q['role']=='held'];ah=[q for q in after if q['role']=='held']
    bm=float(np.mean([q['rms_px'] for q in bh]));am=float(np.mean([q['rms_px'] for q in ah]))
    improve=1-am/bm
    ok=bool(sol.success and all(q['rms_px']<=5 and q['p95_px']<=8 for q in ah) and improve>=.10)
    # Finite-difference Jacobian of residual wrt metres, condition separately.
    sv=np.linalg.svd(sol.jac,compute_uv=False)
    control=np.stack([a,sol.x,c])
    return {'status':'conditional_local_guide' if ok else 'abstain','gates':{'solver_success':bool(sol.success),'held_rms_max_px':max(q['rms_px'] for q in ah),'held_p95_max_px':max(q['p95_px'] for q in ah),'held_mean_rms_relative_gain':improve},'controls_world_m':control.tolist(),'curve_length_m':float(np.linalg.norm(np.diff(bez(*control),axis=0),axis=1).sum()),'endpoint_distance_m':float(np.linalg.norm(a-c)), 'same_endpoints_straight':before,'quadratic':after,'mean_held_straight_rms_px':bm,'mean_held_curve_rms_px':am,'control_offset_from_midpoint_m':(sol.x-midpoint).tolist(),'bound_hits':(np.abs(sol.x-midpoint)>=.019999).tolist(),'jacobian_rank':int(np.linalg.matrix_rank(sol.jac)),'jacobian_condition_m_params':float(sv[0]/sv[-1]) if sv[-1]>0 else None,'nfev':sol.nfev}
t=time.monotonic()
variants=[]
for v in r['camera_sensitivity']:
    cs=cameras(v)
    pts={k:solve_point(cs,k) for k in labels}
    b=curve_one(cs,pts['flared_hook_crease_free_end'],v['hair_tip'])
    variants.append({'variant':v['variant'],'omitted_label':v.get('omitted_label'),'camera_yaw_deg':v['yaw_deg'],'camera_scale':v['scale'],'source_camera_fit_rms_px':v['camera_fit_rms_px'],'points':pts,'local_guide':b})
nom=variants[0]; out={'scope':'Read-only actual Willow source semantic point and visible terminal guide qualification. No mesh or camera refit. Point-held frames are historical same-source views with different feature observations excluded from fit; not true external camera truth or independent material surface. Quadratic guide represents observed visible ink-to-tip path only, not strand centerline or full sheet.','source_video_sha256':r['source_video_sha256'],'prior_camera_result_sha256':sha(P/'result.json'),'observations_sha256':sha(A/'observations.json'),'gauge':{'near_pupil_world_m':g.tolist(),'interocular_m':gauge_eye_dist_m,'front_m_per_px':mpp,'axes':'+X front viewer right,+Y up,+Z front','uncertainty':'Existing prior source scale/eye gauge approximate, not metric 3D truth'},'train':tr,'held':he,'camera_variants':variants}
# Conservative per-label sensitivity summary, no rejected points promoted.
summary={}
for k in labels:
    qs=[v['points'][k] for v in variants]
    boxes=[q['conditional_box']['box_world_m'] for q in qs if q['conditional_box']['status']=='feasible']
    union=[[min(a[i][0] for a in boxes),max(a[i][1] for a in boxes)] for i in range(3)] if boxes else None
    qualifies=[q for q in qs if q['nominal_status']=='conditional_point']
    summary[k]={'nominal_status':qs[0]['nominal_status'],'point_and_held_qualification_variants':len(qualifies),'total_camera_variants':len(qs),'conditional_union_box_world_m':union,'nominal_held_max_px':qs[0]['held_max_px'],'conditional_variants_that_fail':[{'omitted':v['omitted_label'],'variant':v['variant'],'reason':q['triangulation'].get('reason') if q['triangulation']['status']!='accepted' else 'held_gate'} for v,q in zip(variants,qs) if q['nominal_status']!='conditional_point']}
    if qs[0]['nominal_status']=='conditional_point':
        xyz=np.asarray(qs[0]['triangulation']['xyz']);summary[k]['nominal_xyz_world_m']=xyz.tolist();summary[k]['nominal_relative_z_eye_distance_units']=(xyz[2]-g[2])/gauge_eye_dist_m
        if union:
            sz=[g[2]+zshift+(v-g[2])*scale for v in union[2] for zshift in [-.01,.01] for scale in [.95,1.05]]
            summary[k]['assumed_gauge_sensitivity_Z_m_not_CI']=[min(sz),max(sz)]
out['point_summary']=summary;out['curve_sensitivity']={'conditional_local_guide_pass_variants':sum(v['local_guide']['status']=='conditional_local_guide' for v in variants),'total_camera_variants':len(variants),'variant_statuses':[{'omitted':v['omitted_label'],'variant':v['variant'],'status':v['local_guide']['status'],'gates':v['local_guide'].get('gates')} for v in variants]}
out['runtime_seconds']=time.monotonic()-t
(A/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps({'points':summary,'nominal':{k:{'fit_rms':q['triangulation'].get('weighted_rms_px'),'fit_max':q['triangulation'].get('max_error_px'),'held_max':q['held_max_px'],'status':q['nominal_status']} for k,q in nom['points'].items()},'curve':nom['local_guide'],'curve_sens':out['curve_sensitivity'],'time':out['runtime_seconds']},indent=2))
