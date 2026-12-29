"""Held direct source rays, actual native fixed chart, and actual isolated patch CPU rasters."""
from common import *
from glb import read_glb
import subprocess,time
t0=time.perf_counter()
subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],check=True)
assert not Path('evaluation.json').exists()
C,P,F=read_source();T=P[F]
with np.load('source-observation-private.npz',allow_pickle=False) as z:
    xy=z['chart_xy']; f=z['chart_F']; vi=z['source_vertex_ids']; fi=z['source_face_ids'];train_q=z['train_xy'];train_z=z['train_z']
source=P[vi].copy();sourceT=source[f];N0,A0=normal(sourceT)
assert np.array_equal(source[:,:2],xy) and np.array_equal(vi[f],F[fi])
q=np.array([(x,y) for y in (-30,-20,-7.5,7.5,20,30) for x in (-12,-7.5,7.5,12)],float)
hits=[ray_first(T,z) for z in q]
assert all(i>=0 and d is not None for i,d,w in hits)
held=np.array([d for i,d,w in hits])
assert len(held)==24
source_gap=(held.reshape(6,4)[:,:2]-held.reshape(6,4)[:,[-1,-2]]).ravel()
def stats(a):
    a=np.abs(a);return {'rms':float(np.sqrt(np.mean(a*a))),'mae':float(a.mean()),'p95':float(np.percentile(a,95)),'max':float(a.max())}
def axes(y,p):
    a,b=np.deg2rad([y,p]);r=np.array([np.cos(a),0,-np.sin(a)]);n=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);u=np.cross(n,r)
    return np.stack([r,u,n])
cams=[(0,0),(-35,0),(35,0),(-35,15),(35,15)]
S=256; span=80.;center=np.array([0.,0.,30.])
def raster(p,f,y,pitch):
    M=axes(y,pitch); X=(p-center)@M.T
    pix=np.c_[S*(X[:,0]/span+.5),S*(.5-X[:,1]/span),X[:,2]]
    depth=np.full((S,S),-np.inf);owner=np.full((S,S),-1,int)
    for i,t in enumerate(pix[f]):
        floor=np.maximum(0,np.floor(t[:,:2].min(0)).astype(int));ceil=np.minimum(S-1,np.ceil(t[:,:2].max(0)).astype(int))
        if np.any(floor>ceil):continue
        ix,iy=np.meshgrid(np.arange(floor[0],ceil[0]+1),np.arange(floor[1],ceil[1]+1))
        u=t[1,:2]-t[0,:2];v=t[2,:2]-t[0,:2];det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1e-10:continue
        x=ix+.5-t[0,0];yq=iy+.5-t[0,1];a=(x*v[1]-yq*v[0])/det;b=(u[0]*yq-u[1]*x)/det
        z=t[0,2]+a*(t[1,2]-t[0,2])+b*(t[2,2]-t[0,2])
        ok=(a>=-1e-10)&(b>=-1e-10)&(1-a-b>=-1e-10)&(z>depth[iy,ix])
        iy,ix=iy[ok],ix[ok];depth[iy,ix]=z[ok];owner[iy,ix]=i
    return depth,owner
def compare_raster(d0,o0,d,o):
    a=o0>=0;b=o>=0;m=a&b
    assert m.any()
    return {'iou':float(m.sum()/(a|b).sum()),'common_pixels':int(m.sum()),'source_pixels':int(a.sum()),'candidate_pixels':int(b.sum()),'depth_mm':stats(d[m]-d0[m])}
orig_r=[raster(source,f,*c) for c in cams]
data={'source_P':source,'F':f,'native_face_ids':fi,'source_vertex_ids':vi,'held_xy':q,'held_depth':held,'source_gap':source_gap,'train_q':train_q,'train_z':train_z}
for k,(d,o) in enumerate(orig_r):
    data['source_depth_'+str(k)]=d;data['source_owner_'+str(k)]=o
res={}
for a in 'AB':
    z=np.load('candidates/'+a+'.npz',allow_pickle=False);c=z['coefficients'];p=z['P'];f2=z['F']
    pb,fb=read_glb('candidates/'+a+'.glb')
    assert np.array_equal(f2,f) and np.array_equal(fb,f) and np.array_equal(pb,np.asarray(p/1000,dtype='<f4')) and np.array_equal(p[:,:2],xy)
    # Actual binary candidate position used in geometric evaluation (metres read back to mm).
    pbin=1000*pb.astype(float); n,ar=normal(pbin[f])
    ang=np.rad2deg(np.arccos(np.clip((N0*n).sum(1),-1,1)))
    area=ar/A0
    pred=design(q,a)@c;gap=(pred.reshape(6,4)[:,:2]-pred.reshape(6,4)[:,[-1,-2]]).ravel()
    train=stats(design(train_q,a)@c-train_z)
    h=stats(pred-held);g=stats(gap-source_gap);vert=stats(np.linalg.norm(pbin-source,axis=1))
    ov=overlap(pbin[f][:,:,:2])
    top=topology(f,len(pbin))
    rr=[]
    for k,cam in enumerate(cams):
        d,o=raster(pbin,f,*cam);rr.append({'yaw_deg':cam[0],'pitch_deg':cam[1],**compare_raster(*orig_r[k],d,o)})
        data[a+'_depth_'+str(k)]=d;data[a+'_owner_'+str(k)]=o
    geom={'native_vertex_error_mm':vert,'same_native_facet_normal_deg':stats(ang),'area_ratio_min':float(area.min()),'area_ratio_max':float(area.max()),'source_facing_reverse_count':int(np.count_nonzero((N0*n).sum(1)<=0)),'nonpositive_Z_facet_count':int(np.count_nonzero(n[:,2]<=0)),'overlap':ov,'topology':top,'native_index_exact':bool(np.array_equal(fb,f)),'native_xy_roundtrip_max_mm':float(np.max(abs(pbin[:,:2]-xy))),'native_binary_P_raw_float32_exact':True,'native_source_shape_worst_vertex_id':int(vi[np.argmax(np.linalg.norm(pbin-source,axis=1))]),'native_source_normal_worst_face_id':int(fi[np.argmax(ang)])}
    gate={
    'train21 RMS<=2 and max<=4mm':train['rms']<=2 and train['max']<=4,
    'held24 genuine direct ray RMS<=2 and max<=4mm':h['rms']<=2 and h['max']<=4,
    'native36 vertex RMS<=2 and max<=4mm':vert['rms']<=2 and vert['max']<=4,
    'native49 geometry normal P95<=22 and max<=35deg':geom['same_native_facet_normal_deg']['p95']<=22 and geom['same_native_facet_normal_deg']['max']<=35,
    'native area .5..2, no reversals, graph overlap or topology change':bool(area.min()>=.5 and area.max()<=2 and geom['source_facing_reverse_count']==0 and geom['nonpositive_Z_facet_count']==0 and ov['pair_count']==0 and top['Euler']==1 and top['boundary_loops']==1 and top['nonmanifold_edges']==0 and top['same_directed_edges']==0 and top['face_connected'] and top['boundary_degree2']),
    'actual 5 projected masks IoU>=.92 all':min(r['iou'] for r in rr)>=.92,
    'actual 5 common native mesh depth MAE<=2/P95<=4mm all':all(r['depth_mm']['mae']<=2 and r['depth_mm']['p95']<=4 for r in rr),
    'native binary index and float32 P exact / XY error<=.001mm':geom['native_index_exact'] and geom['native_binary_P_raw_float32_exact'] and geom['native_xy_roundtrip_max_mm']<=.001}
    res[a]={'train':train,'held_actual_ray':h,'held_bilateral_gap':g,'native':geom,'actual_raster':rr,'gates':gate,'pass_count':sum(gate.values()),'total_gates':len(gate)}
    data[a+'_P']=pbin;data[a+'_actual_facet_angle']=ang;data[a+'_held_pred']=pred;data[a+'_gap']=gap
a,b=res['A'],res['B'];h0=a['held_actual_ray']['rms'];h1=b['held_actual_ray']['rms'];g0=a['held_bilateral_gap']['rms'];g1=b['held_bilateral_gap']['rms']
comp={
'held ray RMS reduction >=10% and .2mm':h1<=.9*h0 and h0-h1>=.2,
'held bilateral gap RMS reduction >=20% and .5mm':g1<=.8*g0 and g0-g1>=.5,
'native facet normal P95 noninferiority +3deg':b['native']['same_native_facet_normal_deg']['p95']<=a['native']['same_native_facet_normal_deg']['p95']+3,
'worst actual mask IoU noninferiority -.02':min(r['iou'] for r in b['actual_raster'])>=min(r['iou'] for r in a['actual_raster'])-.02}
np.savez_compressed('actual-evaluation-private.npz',**data)
emit('evaluation.json',{'candidate_freeze_sha':sha('candidate-freeze.sha256'),'source_sha':sha('input/native-geometry.npz'),'held_scope':'24 new true full-source anterior first-hit depths; genuinely native known source, not RGB or hidden depth inference. Actual 36 source native vertices/49 faces on isolated patch, no body integration/motion/seam. Exact fixed front and 4 new oblique/tilt views of same open mesh chart. CPU orthographic pixel-centre rays, not commercial renderer appearance.','held_actual_native_face_count':len(set(i for i,d,w in hits)),'held_count':len(q),'source_gap_mm':source_gap.tolist(),'actual_camera_cases':cams,'output':res,'comparative':comp,'comparative_pass_count':sum(comp.values()),'comparative_total':len(comp),'held_ray_gain_pct':float(100*(1-h1/h0)),'held_gap_gain_pct':float(100*(1-g1/g0)),'strict_b_accept':all(b['gates'].values()) and all(comp.values()),'evaluation_arrays_sha':sha('actual-evaluation-private.npz'),'evaluation_seconds':time.perf_counter()-t0})
print(json.dumps({'absolute':{a:{'passed':v['pass_count'],'of':v['total_gates'],'held':v['held_actual_ray'],'gap':v['held_bilateral_gap'],'native_normal':v['native']['same_native_facet_normal_deg'],'native_vertex':v['native']['native_vertex_error_mm'],'mask_min':min(r['iou'] for r in v['actual_raster']),'gates':v['gates']} for a,v in res.items()},'relative':comp,'held_ray_gain_pct':float(100*(1-h1/h0)),'held_gap_gain_pct':float(100*(1-g1/g0))},indent=2))
