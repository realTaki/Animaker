"""Actual old/V5 semantic interface diagnosis; no topology or native model edits."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.spatial import cKDTree
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB,join
from base.qa.render_views import Camera,raster
D=Path(__file__).parent
A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));B=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_ROUND2_WORK}/candidate-v5.glb'))
AP={p.name:p for p in A.parts()};BP={p.name:p for p in B.parts()}
AS={n:(i,p)for i,k,n,p in A.surfaces()};BS={n:(i,p)for i,k,n,p in B.surfaces()}
def rings(p):
    q,inv=np.unique(np.asarray(p.points,np.float32),axis=0,return_inverse=True);F=inv[p.triangles]
    directed=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E=np.sort(directed,axis=1);e,n=np.unique(E,axis=0,return_counts=True)
    keys={tuple(x)for x in e[n==1]};d=[(int(a),int(b))for a,b in directed if tuple(sorted((a,b)))in keys]
    g=defaultdict(list)
    for a,b in d:g[a].append(b)
    assert all(len(x)==1 for x in g.values()),p.name
    left=set(g);rows=[]
    while left:
        start=min(left);seq=[start];left.remove(start);k=g[start][0]
        while k!=start:
            assert k in left;k0=k;left.remove(k);seq.append(k);k=g[k0][0]
        rows.append(q[seq].astype(float))
    return sorted(rows,key=lambda x:(len(x),x[:,0].mean()))
def named_eyes(p):
    q=[x for x in rings(p) if abs(x[:,0].mean())>.03]
    assert len(q)==2
    return {'R':min(q,key=lambda x:x[:,0].mean()),'L':max(q,key=lambda x:x[:,0].mean())}
def align(a,b):
    assert len(a)==len(b)
    options=[]
    for rev in [False,True]:
        b0=b[::-1] if rev else b
        for j in range(len(b)):
            bb=np.roll(b0,j,axis=0);d=np.linalg.norm(a-bb,axis=1)
            options.append((np.mean(d*d),rev,j,bb,d))
    q=min(options,key=lambda x:x[0])
    return q[3],q[4],q[1],q[2]
def weights(m,part,surf,xyz):
    n,pr=surf[part.name];att=pr['attributes'];J=m.array(att['JOINTS_0']);W=m.array(att['WEIGHTS_0']);jn=m.doc['skins'][m.nodes[n]['skin']]['joints'];mp=[m.nodes[x]['name']for x in jn];raw=np.asarray(part.points,np.float32)
    out=[]
    for x in np.asarray(xyz,np.float32):
        ids=np.flatnonzero(np.all(raw==x,axis=1));assert len(ids)
        z=[]
        for j in ids:
            weights={}
            for k,w in zip(J[j],W[j]):
                if w:weights[mp[int(k)]]=weights.get(mp[int(k)],0)+float(w)
            z.append(weights)
        out.append(z)
    return out
def compare(a,b,pa,pb,m,surf):
    ordered,delta,rev,shift=align(a,b)
    wa=weights(m,pa,surf,a);wb=weights(m,pb,surf,ordered)
    dif=[]
    for aa,bb in zip(wa,wb):
        for x in aa:
            for y in bb:dif.append(max([abs(x.get(k,0)-y.get(k,0))for k in x.keys()|y.keys()]or[0]))
    return {'skin_boundary_count':len(a),'optic_boundary_count':len(b),'ordered_match_reversed':bool(rev),'cyclic_shift':shift,'paired_rim_gap_mm_rms_p50_p95_max':[float(np.sqrt(np.mean(delta**2))*1000),*np.percentile(delta*1000,[50,95,100]).tolist()],
            'skin_minus_optic_mean_xyz_mm':((a-ordered).mean(0)*1000).tolist(),
            'skin_minus_optic_max_abs_xyz_mm':(np.max(abs(a-ordered),axis=0)*1000).tolist(),'matched_weight_max_abs_delta':max(dif),'weight_rows_disagree_gt1e7':sum(x>1e-7 for x in dif)}
def poly_dist(p,q):
    a=q;d=np.roll(q,-1,axis=0)-q;v=p[:,None]-a;den=np.sum(d*d,axis=1)
    t=np.clip(np.einsum('nki,ki->nk',v,d)/den,0,1)
    return np.linalg.norm(v-t[:,:,None]*d[None],axis=2).min(1)
AR=named_eyes(AP['head/0']); BR=named_eyes(BP['new-head.craniofacial-skin/0'])
out={'scope':'Actual old same-role 36-rim geometric ordered diagnostics versus current 24-rim; no direct topology remap or metric source truth.'}
out['prior_eye_rims']={};out['current_eye_rims']={};out['old_vs_current_eye_rims']={}
for side in ('R','L'):
    old_eye=AP[f'eye.{side}/0']; new_eye=BP[f'new-head.eye-optical-{side}/0']
    oldring=rings(old_eye)[0];newring=rings(new_eye)[0]
    out['prior_eye_rims'][side]=compare(AR[side],oldring,AP['head/0'],old_eye,A,AS)
    out['current_eye_rims'][side]=compare(BR[side],newring,BP['new-head.craniofacial-skin/0'],new_eye,B,BS)
    dd=np.r_[poly_dist(AR[side],BR[side]),poly_dist(BR[side],AR[side])]*1000
    out['old_vs_current_eye_rims'][side]={'symmetric_boundary_polyline_mm_p50_p95_max':np.percentile(dd,[50,95,100]).tolist(),'old_skin_center_m':AR[side].mean(0).tolist(),'current_skin_center_m':BR[side].mean(0).tolist()}
# Read actual new body cap rim = exact same old skin P, after 8 original cap T were removed.
body0=AP['skin.shared-body-field/0'];body1=BP['skin.shared-body-field/0']
assert np.array_equal(body0.points,body1.points)
Bqr=rings(body1);assert len(Bqr)==1 and len(Bqr[0])==10
qr=Bqr[0];top=qr.mean(0)
f0={tuple(x)for x in body0.triangles.tolist()};f1={tuple(x)for x in body1.triangles.tolist()}
assert f1<=f0 and len(f0-f1)==8
# Actual old underside ray at each unchanged body rim XZ. First +Y hit on real head faces, no source truth.
head=AP['head/0'];hp=head.points;HF=head.triangles;T=hp[HF];xz=T[:,:,[0,2]];ab=xz[:,1]-xz[:,0];ac=xz[:,2]-xz[:,0]
det=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0];valid=np.abs(det)>1e-13
ray_hits=[]
for q in qr:
    p=q[[0,2]];d=p-xz[:,0];u=np.divide(d[:,0]*ac[:,1]-d[:,1]*ac[:,0],det,out=np.full_like(det,np.nan),where=valid)
    v=np.divide(ab[:,0]*d[:,1]-ab[:,1]*d[:,0],det,out=np.full_like(det,np.nan),where=valid)
    good=valid&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)
    hits=np.flatnonzero(good);assert len(hits)>0
    Y=T[:,0,1]+u*(T[:,1,1]-T[:,0,1])+v*(T[:,2,1]-T[:,0,1])
    j=int(hits[np.argmin(Y[hits])]);normal=np.cross(T[j,1]-T[j,0],T[j,2]-T[j,0]);normal/=np.linalg.norm(normal)
    x=np.array([q[0],Y[j],q[2]])
    ray_hits.append({'body_ring_xyz_m':q.tolist(),'old_underside_xyz_m':x.tolist(),'old_triangle_id':j,'old_barycentric':[float(1-u[j]-v[j]),float(u[j]),float(v[j])],'old_triangle_normal':normal.tolist(),'vertical_gap_m':float(x[1]-q[1]),'all_hit_Y_m':Y[hits].tolist()})
H=np.array([x['old_underside_xyz_m']for x in ray_hits]);d=H[:,1]-qr[:,1]
# Can observe which actual old underside anchors are frontmost in supplied fixed registration; this is native visibility only.
acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));pre=json.load(open(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')))
pp=[p for p in AP.values()if not p.name.startswith('hair.')];p,F,owner=join(pp)
visibility=[]
for f in [0,45,70,90,138]:
    if f>=len(acq['yaw']):continue
    yaw=float(acq['yaw'][f]);cam=Camera([0,1.45,0],.38,yaw,0,(380,320));P=cam(p);Hxy=cam(H)
    hit,bar,near=raster(P,F,(380,320),np.array([not q.two_sided for q in pp])[owner])
    ans=[]
    for x in Hxy:
        xx,yy=np.floor(x[:2]).astype(int)
        if not(0<=xx<320 and 0<=yy<380):ans.append('out_of_view');continue
        n=near[yy,xx]
        # Sampling nearest center only, ±1mm local tolerance, don't call hidden if no real covered fragment.
        if not np.isfinite(n):ans.append('unknown')
        elif x[2]>=n-.001:ans.append('near_frontmost')
        else:ans.append('covered_here')
    visibility.append({'frame':f,'yaw':yaw,'near_frontmost':ans.count('near_frontmost'),'covered_here':ans.count('covered_here'),'unknown':ans.count('unknown'),'out_of_view':ans.count('out_of_view'),'per_ring':ans})
# Inspect direct whole-head horizontal slice at body ring average: its span is not the proposed local neck opening.
y=float(top[1]);points=[]
for t in T:
    e=[]
    for i,j in [(0,1),(1,2),(2,0)]:
        if (t[i,1]-y)*(t[j,1]-y)<0:
            s=(y-t[i,1])/(t[j,1]-t[i,1]);e.append(t[i]+s*(t[j]-t[i]))
    if len(e)==2:points.extend(e)
Q=np.array(points)
out['neck_attachment']={'body_ring_count':len(qr),'old_body_cap_triangles_removed_in_v5':len(f0-f1),'same_actual_body_world_P':True,'body_ring_bounds_m':[qr.min(0).tolist(),qr.max(0).tolist()],'body_ring_center_m':top.tolist(),'old_underside_vertical_rays_hit_count':len(H),'old_underside_ring_bounds_m':[H.min(0).tolist(),H.max(0).tolist()],'vertical_gap_mm_min_median_max':np.percentile(d*1000,[0,50,100]).tolist(),'old_underside_y_range_mm':(H[:,1].min()*1000,H[:,1].max()*1000),'old_underside_ray_anchor_normal_y_minmax':[min(x['old_triangle_normal'][1]for x in ray_hits),max(x['old_triangle_normal'][1]for x in ray_hits)],'old_body_ring_horizontal_head_slice_XZ_extent_mm':((Q.max(0)-Q.min(0))[[0,2]]*1000).tolist() if len(Q) else None,'body_ring_XZ_extent_mm':((qr.max(0)-qr.min(0))[[0,2]]*1000).tolist(),'ray_anchor_details':ray_hits,'sampled_native_visibility':visibility,'scope':'Vertical lower hit on exact old head along actual same native body ring X/Z, not cut topology or desired neck shape. A closed sequence of samples is not a validated manifold loop. Native point visibility uses actual z-buffer near 1mm at nearest pixel only; not source truth.'}
(D/'ordered-rims-and-neck.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k!='neck_attachment'},indent=2));print(json.dumps({k:v for k,v in out['neck_attachment'].items()if k!='ray_anchor_details'},indent=2))
