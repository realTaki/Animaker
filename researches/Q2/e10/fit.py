"""Q2/e10 observation-only contour base and attenuated AI normal relief."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.interpolate import PchipInterpolator

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text())
ARMS=['A-hull-front','E-absolute-normal','B-contour-ellipse','C-front-high','D-multiview-high','H-multiview-low-high']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def smoothstep(t):
    x=np.clip(t,0,1);return x*x*(3-2*x)
def read_inputs(root):
    obs=root/'private-dataset'/'observations'; meta=json.loads((obs/'cameras.json').read_text())['train']
    o=[]
    for rec in meta:
        file=obs/rec['name'];assert sha(file)==rec['sha256']
        # Intentionally read masks/labels ONLY; true source normal fields not accessed.
        with np.load(file) as q:o.append(dict(camera=rec['camera'],mask=q['mask'],labels=q['labels']))
    oracle=root/'private-frozen';front=root/'ai-stage'/'private-frozen';multi=root/'ai-multiview'/'private-frozen'
    assert sha(oracle/'freeze.json')==CFG['e9_oracle_freeze_sha256']
    assert sha(front/'freeze.json')==CFG['e9_front_ai_freeze_sha256']
    assert sha(multi/'freeze.json')==CFG['e9_multi_ai_freeze_sha256']
    O=json.loads((oracle/'freeze.json').read_text()); F=json.loads((front/'freeze.json').read_text()); M=json.loads((multi/'freeze.json').read_text())
    pred_dirs=[front,multi,multi]; pred_rows=[F]+M['rows'];pred=[]
    for i,(d,r) in enumerate(zip(pred_dirs,pred_rows)):
        candidate=d/('E-predicted-split-00.npz' if i==0 else r['candidate']['name'])
        registered=d/('registered-prediction.npz' if i==0 else r['registered_name'])
        assert sha(candidate)==r['candidate']['sha256'];assert sha(registered)==r['registered_sha256']
        with np.load(candidate) as q, np.load(registered) as n:
            pred.append(dict(depth_m=q['depth_m'],component=q['component'],valid=n['valid'],candidate_sha256=sha(candidate),registered_sha256=sha(registered)))
    ap=oracle/O['rows'][0]['arms']['A-hull-front']['name'];assert sha(ap)==O['rows'][0]['arms']['A-hull-front']['sha256']
    with np.load(ap) as q: A=q['depth_m']
    return o,pred,A,dict(observation_manifest_sha256=sha(obs/'cameras.json'),oracle_freeze_sha256=sha(oracle/'freeze.json'),front_freeze_sha256=sha(front/'freeze.json'),multi_freeze_sha256=sha(multi/'freeze.json'))

def supports(m):
    W=m.shape[1];out=np.full((m.shape[0],2),np.nan,float)
    for y in range(len(m)):
        x=np.flatnonzero(m[y])
        if len(x):out[y]=[(x[0]+x[-1]+1)/2-W/2,(x[-1]-x[0]+1)/2]
    return out
def contour_base(obs):
    m=obs[0]['mask']; W=m.shape[0]; xyz=[supports(o['mask']) for o in obs]; S=np.stack(xyz)
    assert [o['camera']['yaw_deg'] for o in obs]==[0,45,-45]
    ylo,yhi=np.where(m)[0][[0,-1]];dy=np.arange(ylo,yhi+1)
    good=np.isfinite(S[:,dy,:]).all(axis=(0,2)); yvalid=dy[good]
    if len(yvalid)<CFG['row_controls']:raise ValueError('Insufficient silhouette overlap')
    sm=S[:,yvalid,0];sr=S[:,yvalid,1]
    xc=sm[0];rx=sr[0];zc=(sm[2]-sm[1])/np.sqrt(2)
    qzz=np.maximum(sr[1]**2+sr[2]**2-rx**2,(CFG['min_depth_radius_ratio']*rx)**2)
    rz=np.sqrt(qzz);qxz=(sr[2]**2-sr[1]**2)/2
    rho=np.clip(qxz/np.maximum(rx*rz,1e-9),-CFG['max_abs_correlation'],CFG['max_abs_correlation'])
    raw=np.stack([xc,zc,rx,rz,rho],axis=1)
    knots=np.linspace(ylo,yhi,CFG['row_controls'])
    regular=[]
    for k in range(5):
        interp=np.interp(dy,yvalid,raw[:,k])
        gauss=gaussian_filter(interp,CFG['row_smooth_sigma_px'],mode='nearest')
        regular.append(np.interp(knots,dy,gauss))
    controls=np.stack(regular,axis=1); loc=PchipInterpolator(knots,controls,axis=0)(dy)
    Y,X=np.where(m);xc,zc,rx,rz,rho=loc[Y-ylo].T;dx=X+.5-W/2-xc
    t=dx/rx;tc=np.clip(t,-CFG['ellipse_clamp_t'],CFG['ellipse_clamp_t'])
    # Conditional front branch of row covariance ellipse, positive toward camera.
    zz=zc+rho*rz*tc+rz*np.sqrt(np.maximum(0,1-rho*rho))*np.sqrt(np.maximum(0,1-tc*tc))
    depth=np.full(m.shape,np.nan,np.float32);depth[Y,X]=zz/obs[0]['camera']['scale']
    return depth,dict(row_knots_px=knots.tolist(),row_parameters_px=controls.tolist(),parameter_order=['x_center','toward_center','x_radius','toward_radius','xz_correlation'],rows_valid=len(yvalid),rows_domain=len(dy),clamped_fraction=float((np.abs(t)>CFG['ellipse_clamp_t']).mean()),forehead_ymin=int(ylo),forehead_ymax=int(yhi))

def normals(d,s):
    valid=np.isfinite(d);dx=np.zeros_like(d);dy=np.zeros_like(d);nx=np.zeros(d.shape,int);ny=nx.copy()
    m=valid[:,1:]&valid[:,:-1];g=(d[:,1:][m]-d[:,:-1][m])*s
    dx[:,1:][m]+=g;dx[:,:-1][m]+=g;nx[:,1:][m]+=1;nx[:,:-1][m]+=1
    m=valid[1:,:]&valid[:-1,:];g=(d[1:,:][m]-d[:-1,:][m])*s
    dy[1:,:][m]+=g;dy[:-1,:][m]+=g;ny[1:,:][m]+=1;ny[:-1,:][m]+=1
    out=np.stack([-dx/np.maximum(nx,1),dy/np.maximum(ny,1),np.ones_like(d)],axis=-1)
    return out/np.maximum(np.linalg.norm(out,axis=-1,keepdims=True),1e-12)
def high_low(pred):
    d=pred['depth_m'];comp=pred['component'];valid=pred['valid']
    low=np.full(d.shape,np.nan,np.float32);high=np.zeros(d.shape,np.float32);taper=np.zeros(d.shape,np.float32)
    for k,count in zip(*np.unique(comp[comp>=0],return_counts=True)):
        if count<CFG['min_component_pixels']:continue
        m=(comp==k)&np.isfinite(d); den=gaussian_filter(m.astype(float),CFG['gaussian_lowpass_sigma_px'],mode='constant');numer=gaussian_filter(np.where(m,d,0).astype(float),CFG['gaussian_lowpass_sigma_px'],mode='constant')
        l=numer/np.maximum(den,1e-12);low[m]=l[m];high[m]=d[m]-l[m]
        taper[m]=np.clip(distance_transform_edt(m)[m]/CFG['component_boundary_taper_px'],0,1)
    taper*=valid
    return low,high,taper

def relief(obs,pred,B):
    m=np.isfinite(B);Y,X=np.where(m);cam=obs[0]['camera'];W=cam['size'];s=cam['scale'];R0=np.asarray(cam['R']);N0=normals(B,s)[m]
    P=np.c_[(X+.5-W/2)/s,(W/2-Y-.5)/s,B[m]]@R0;N=N0@R0;lab=obs[0]['labels'][m]
    contrib=[];weights=[];lo_contrib=[];summary=[]
    for j,(o,pr) in enumerate(zip(obs,pred)):
        c=o['camera'];R=np.asarray(c['R']);Q=P@R.T;nc=N@R.T
        u=np.floor(Q[:,0]*c['scale']+W/2).astype(int);v=np.floor(W/2-Q[:,1]*c['scale']).astype(int)
        inside=(u>=0)&(u<W)&(v>=0)&(v<W);iu=u.clip(0,W-1);iv=v.clip(0,W-1)
        idx=iv*W+iu;zmax=np.full(W*W,-np.inf);np.maximum.at(zmax,idx[inside],Q[inside,2])
        zvisible=inside&(Q[:,2]>=zmax[idx]-CFG['view_visibility_tolerance_mm']*1e-3)
        low,high,taper=high_low(pr); eligible=zvisible&o['mask'][iv,iu]&(o['labels'][iv,iu]==lab)&(nc[:,2]>=CFG['min_view_normal_cosine'])&np.isfinite(low[iv,iu])
        w=np.where(eligible,np.maximum(nc[:,2],0)**CFG['view_weight_exponent']*taper[iv,iu],0.)
        factor=np.maximum(N0[:,2],0)/np.maximum(nc[:,2],CFG['min_view_normal_cosine'])
        # Bound per-camera view-depth terms before conversion; final frontal bound applied after blending.
        h=np.clip(high[iv,iu],-CFG['high_clip_mm']*1e-3,CFG['high_clip_mm']*1e-3)*factor
        low_d=np.where(eligible,low[iv,iu]-Q[:,2],0)
        lo=np.clip(low_d,-CFG['low_clip_mm']*1e-3,CFG['low_clip_mm']*1e-3)*factor
        contrib.append(h);lo_contrib.append(lo);weights.append(w)
        summary.append(dict(view=j,eligible_pixels=int(eligible.sum()),positive_weight_pixels=int((w>0).sum()),weight_sum=float(w.sum()),mean_camera_high_abs_mm=float(np.mean(np.abs(h[w>0]))*1e3) if np.any(w>0) else None))
    ww=np.stack(weights);HH=np.stack(contrib);LL=np.stack(lo_contrib)
    # Freeze upper skull band and noncarrier labels; taper the facial boundary per original observation.
    yy=(Y-Y.min())/max(1,Y.max()-Y.min());maskgate=smoothstep((yy-CFG['forehead_start_fraction'])/CFG['forehead_ramp_fraction'])*np.isin(lab,CFG['relief_parts'])
    # Preserve actual component boundaries in canonical view as well.
    fronttaper=np.zeros(m.shape,float)
    for k in CFG['relief_parts']:
        fk=obs[0]['labels']==k;fronttaper[fk]=np.clip(distance_transform_edt(fk)[fk]/CFG['component_boundary_taper_px'],0,1)
    maskgate*=fronttaper[Y,X]
    def combine(k,low=False):
        w=ww[:k];tot=w.sum(0);v=(w*(LL if low else HH)[:k]).sum(0)/np.maximum(tot,1e-30)
        clip=CFG['low_clip_mm' if low else 'high_clip_mm']*1e-3;strength=CFG['low_strength' if low else 'high_strength']
        return np.clip(v,-clip,clip)*strength*maskgate
    C=combine(1);D=combine(3);L=combine(3,True);H=D+L
    out=[]
    for k,z in [('C-front-high',C),('D-multiview-high',D),('H-multiview-low-high',H)]:
        d=B.copy();d[Y,X]+=z.astype(np.float32);out.append((k,d))
    diagnostics=dict(per_view=summary,relief_eligible_pixels=int(np.count_nonzero(maskgate)),multi_supported_pixels=int(np.sum((ww>0).sum(0)>=2)),all_supported_pixels=int(np.sum(ww.sum(0)>0)),gate_supported_multi=int(np.sum(((ww>0).sum(0)>=2)&(maskgate>0))),delta_mm={key:dict(max=float(np.max(np.abs(z))*1e3),mean=float(np.mean(np.abs(z))*1e3),nonzero=int(np.count_nonzero(z))) for key,z in [('C-front-high',C),('D-multiview-high',D),('H-multiview-low-high',H)]})
    return out,diagnostics

def mesh_template(mask,stride):
    ys=np.arange(0,mask.shape[0],stride);xs=np.arange(0,mask.shape[1],stride)
    yy,xx=np.meshgrid(ys,xs,indexing='ij');grid=np.arange(yy.size).reshape(yy.shape);valid=mask[yy,xx];tris=[]
    for a,b,c in [(grid[:-1,:-1],grid[1:,:-1],grid[:-1,1:]),(grid[1:,:-1],grid[1:,1:],grid[:-1,1:])]:
        t=np.stack([a,b,c],axis=-1).reshape(-1,3);ok=valid.ravel()[t].all(axis=1);tris.append(t[ok])
    tri=np.concatenate(tris);used=np.unique(tri);I=np.searchsorted(used,tri).astype(np.int32)
    return yy.ravel()[used],xx.ravel()[used],I
def save_mesh(d,Y,X,I,cam):
    W=cam['size'];s=cam['scale'];P=np.c_[(X+.5-W/2)/s,(W/2-Y-.5)/s,d[Y,X]]@np.asarray(cam['R'])
    cross=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]])
    toward=cross@np.asarray(cam['R'])[2]
    assert np.isfinite(P).all() and (toward>0).all()
    return P.astype(np.float32)
def main():
    p=argparse.ArgumentParser();p.add_argument('--e9',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    t=time.perf_counter();obs,pred,A,receipts=read_inputs(a.e9)
    B,base=contour_base(obs);E=pred[0]['depth_m'];same=np.isfinite(A)&np.isfinite(E)&np.isfinite(B);assert np.array_equal(same,obs[0]['mask'])
    edits,diag=relief(obs,pred,B);arms={'A-hull-front':A,'E-absolute-normal':E,'B-contour-ellipse':B,**dict(edits)};assert list(arms)==ARMS
    Y,X,I=mesh_template(same,CFG['mesh_stride_px'])
    a.output.mkdir(parents=True,exist_ok=False);rows={}
    for key,d in arms.items():
        P=save_mesh(d,Y,X,I,obs[0]['camera']);f=a.output/(key+'.npz')
        np.savez_compressed(f,depth_m=d,P=P,I=I,Y=Y,X=X)
        rows[key]=dict(name=f.name,sha256=sha(f),mesh_vertices=len(P),mesh_triangles=len(I),visible_pixels=int(np.isfinite(d).sum()))
    # Controls are private fitted geometry. Only aggregate values/hashes of these controls are public.
    cpath=a.output/'private-contour-controls.json';dump(cpath,base)
    dump(a.output/'freeze.json',dict(input_receipts=receipts,config_sha256=sha(HERE/'config.json'),fit_sha256=sha(HERE/'fit.py'),arms=rows,private_controls_sha256=sha(cpath),base_diagnostics={k:v for k,v in base.items() if k not in ('row_knots_px','row_parameters_px')},relief_diagnostics=diag,prediction_provenance=[{k:v for k,v in pr.items() if k.endswith('sha256')} for pr in pred],elapsed_s=time.perf_counter()-t))
    print('base',base['rows_valid'],len(Y),len(I),'relief',diag,flush=True)
if __name__=='__main__':main()
