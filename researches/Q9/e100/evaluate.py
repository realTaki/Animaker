"""Once frozen: genuine posterior held depth, native matched source chart, fixed direct projection."""
from source import *
import subprocess,time
t0=time.perf_counter()
subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],check=True)
assert not Path('evaluation.json').exists()
C,P,F,owner=read_actual_source();T=P[F]
with np.load('observations-private.npz',allow_pickle=False) as z:
    xy=z['chart_xy'];f=z['chart_F'];vi=z['source_vertex_ids'];fi=z['source_face_ids'];features=z['feature_indices']
    aq=z['A_q'];az=z['A_z'];bq=z['B_q'];bz=z['B_z']
source=P[vi];assert np.array_equal(source[:,:2],xy) and np.array_equal(vi[f],F[fi])
N0,A0=normal(source[f])
# New actual source ray schedule, disjoint from ANY acquisition row.
lattice=np.linspace(-25,65,13);mid=(lattice[:-1]+lattice[1:])/2
q=np.array([(x,y) for y in mid for x in (-12,-7.5,7.5,12)],float)
assert not set(q[:,1])&set(aq[:,1]) and not set(q[:,1])&set(bq[:,1]) and len(q)==48
hit=[ray_first(T,w) for w in q];N,_=normal(T)
assert all(i>=0 and d is not None and d>0 and owner[i] and N[i,2]>0 for i,d,b in hit)
held=np.array([d for i,d,b in hit])
feature_rows={j for i in features.tolist() for j in (i-1,i)}
feature=np.repeat([j in feature_rows for j in range(12)],4);assert feature.sum()==16
def stats(a):
    a=np.abs(a);return {'rms':float(np.sqrt(np.mean(a*a))),'mae':float(a.mean()),'p95':float(np.percentile(a,95)),'max':float(a.max())}
def axes(y,p):
    a,b=np.deg2rad([y,p]);r=np.array([np.cos(a),0,-np.sin(a)]);n=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);u=np.cross(n,r)
    return np.stack([r,u,n])
cams=[(0,0),(-35,0),(35,0),(-35,15),(35,15)];S=256;span=110.;center=np.array([0.,20.,40.])
def raster(p,f,y,pitch):
    M=axes(y,pitch);X=(p-center)@M.T
    pix=np.c_[S*(X[:,0]/span+.5),S*(.5-X[:,1]/span),X[:,2]]
    depth=np.full((S,S),-np.inf);o=np.full((S,S),-1,int)
    for i,t in enumerate(pix[f]):
        lo=np.maximum(0,np.floor(t[:,:2].min(0)).astype(int));hi=np.minimum(S-1,np.ceil(t[:,:2].max(0)).astype(int))
        if np.any(lo>hi):continue
        ix,iy=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
        u=t[1,:2]-t[0,:2];v=t[2,:2]-t[0,:2];det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1e-10:continue
        x=ix+.5-t[0,0];yq=iy+.5-t[0,1];a=(x*v[1]-yq*v[0])/det;b=(u[0]*yq-u[1]*x)/det
        d=t[0,2]+a*(t[1,2]-t[0,2])+b*(t[2,2]-t[0,2])
        ok=(a>=-1e-10)&(b>=-1e-10)&(1-a-b>=-1e-10)&(d>depth[iy,ix])
        iy,ix=iy[ok],ix[ok];depth[iy,ix]=d[ok];o[iy,ix]=i
    return depth,o
def compare(d0,o0,d,o):
    a=o0>=0;b=o>=0;m=a&b;assert m.any()
    return {'iou':float(m.sum()/(a|b).sum()),'common_pixels':int(m.sum()),'source_pixels':int(a.sum()),'candidate_pixels':int(b.sum()),'depth_mm':stats(d[m]-d0[m])}
orig=[raster(source,f,*c) for c in cams]
data={'source_P':source,'F':f,'source_vertex_ids':vi,'source_face_ids':fi,'held_xy':q,'held_depth':held,'is_feature_held':feature,'A_q':aq,'A_z':az,'B_q':bq,'B_z':bz}
for i,(d,o) in enumerate(orig):data['source_depth_'+str(i)]=d;data['source_owner_'+str(i)]=o
res={}
for a,train_q,train_z in [('A',aq,az),('B',bq,bz)]:
    z=np.load('candidates/'+a+'.npz',allow_pickle=False);p=z['P'];f2=z['F'];c=z['coefficients']
    pb,fb=read_glb('candidates/'+a+'.glb')
    assert np.array_equal(f2,f) and np.array_equal(fb,f) and np.array_equal(pb,np.asarray(p/1000,dtype='<f4')) and np.array_equal(p[:,:2],xy)
    # Actual binary GLB geometry used.
    pbin=1000*pb.astype(float);n,ar=normal(pbin[f]);dot=(N0*n).sum(1)
    ang=np.rad2deg(np.arccos(np.clip(dot,-1,1))); area=ar/A0
    pred=design(q)@c;err=pred-held
    train=stats(design(train_q)@c-train_z);h=stats(err);hf=stats(err[feature]);hn=stats(err[~feature]);vert=stats(np.linalg.norm(pbin-source,axis=1))
    ov=overlap(pbin[f][:,:,:2]);top=topology(f,len(pbin));rr=[]
    for k,cam in enumerate(cams):
        d,o=raster(pbin,f,*cam);rr.append({'yaw_deg':cam[0],'pitch_deg':cam[1],**compare(*orig[k],d,o)})
        data[a+'_depth_'+str(k)]=d;data[a+'_owner_'+str(k)]=o
    geom={'native_vertex_error_mm':vert,'native_facet_normal_deg':stats(ang),'area_ratio_min':float(area.min()),'area_ratio_max':float(area.max()),'source_facing_reverse_count':int(np.count_nonzero(dot<=0)),'nonpositive_Z_facet_count':int(np.count_nonzero(n[:,2]<=0)),'overlap':ov,'topology':top,'native_index_exact':True,'native_binary_P_raw_float32_exact':True,'native_xy_roundtrip_max_mm':float(np.max(abs(pbin[:,:2]-xy))),'native_source_shape_worst_vertex_id':int(vi[np.argmax(np.linalg.norm(pbin-source,axis=1))]),'native_source_normal_worst_face_id':int(fi[np.argmax(ang)])}
    g={
    'train21 RMS<=2 and max<=4mm':train['rms']<=2 and train['max']<=4,
    'held48 genuine disjoint depth RMS<=2 and max<=4mm':h['rms']<=2 and h['max']<=4,
    'native36 matched vertex RMS<=2/max<=4mm':vert['rms']<=2 and vert['max']<=4,
    'native46 facet normal P95<=22/max<=35deg':geom['native_facet_normal_deg']['p95']<=22 and geom['native_facet_normal_deg']['max']<=35,
    'native area .5..2, zero reversed facets, projected overlap and same oriented disk':bool(area.min()>=.5 and area.max()<=2 and geom['source_facing_reverse_count']==0 and geom['nonpositive_Z_facet_count']==0 and ov['pair_count']==0 and top['Euler']==1 and top['boundary_loops']==1 and top['boundary_degree2'] and top['face_connected'] and not top['nonmanifold_edges'] and not top['same_directed_edges']),
    'all five actual parent patch mask IoU>=.92':min(x['iou'] for x in rr)>=.92,
    'all five actual common mesh depth MAE<=2/P95<=4mm':all(x['depth_mm']['mae']<=2 and x['depth_mm']['p95']<=4 for x in rr),
    'actual binary ordered I/expected F32 P exact and XY error<=.001mm':geom['native_xy_roundtrip_max_mm']<=.001}
    res[a]={'train':train,'held_all':h,'held_high_curvature_row_neighbors':hf,'held_other':hn,'native':geom,'actual_raster':rr,'gates':g,'pass_count':sum(g.values()),'total_gates':len(g)}
    data[a+'_P']=pbin;data[a+'_held_pred']=pred;data[a+'_actual_facet_angle']=ang
a,b=res['A'],res['B'];h0=a['held_all']['rms'];h1=b['held_all']['rms'];f0=a['held_high_curvature_row_neighbors']['rms'];f1=b['held_high_curvature_row_neighbors']['rms']
comp={
'all held RMS gain>=10% and .15mm':h1<=.9*h0 and h0-h1>=.15,
'feature-neighbor held RMS gain>=10% and .10mm':f1<=.9*f0 and f0-f1>=.10,
'other held RMS noninferiority +.1mm':b['held_other']['rms']<=a['held_other']['rms']+.1,
'native facet normal P95 noninferiority +3deg':b['native']['native_facet_normal_deg']['p95']<=a['native']['native_facet_normal_deg']['p95']+3,
'worst actual mask IoU noninferiority -.02':min(r['iou'] for r in b['actual_raster'])>=min(r['iou'] for r in a['actual_raster'])-.02}
np.savez_compressed('actual-evaluation-private.npz',**data)
emit('evaluation.json',{'candidate_freeze_sha':sha('candidate-freeze.sha256'),'source_sha':sha(BASE/'input/native-geometry.npz'),'held_scope':'48 genuine new direct posterior source depths, disjoint y rows, feature subset16 chosen solely by source-visible side outline before fit, other32. Actual isolated original native chart36V46T, ordinary binary geometry readback, CPU projection not RGB/skin/pose/seam/full model','held_true_native_face_count':len(set(i for i,d,w in hit)),'held_count':48,'feature_held_count':16,'other_held_count':32,'held_feature_y_mm':sorted(set(q[feature,1].tolist())),'actual_camera_cases':cams,'output':res,'comparative':comp,'comparative_pass_count':sum(comp.values()),'comparative_total':len(comp),'held_gain_percent':float(100*(1-h1/h0)),'feature_gain_percent':float(100*(1-f1/f0)),'strict_b_accept':all(b['gates'].values()) and all(comp.values()),'evaluation_arrays_sha':sha('actual-evaluation-private.npz'),'evaluation_seconds':time.perf_counter()-t0})
print(json.dumps({'A_B':{k:{'absolute':v['pass_count'],'of':v['total_gates'],'train':v['train'],'held':v['held_all'],'feature':v['held_high_curvature_row_neighbors'],'other':v['held_other'],'native_vertex':v['native']['native_vertex_error_mm'],'native_normal':v['native']['native_facet_normal_deg'],'mask_min':min(r['iou'] for r in v['actual_raster']),'gates':v['gates']} for k,v in res.items()},'comparison':comp,'held_gain_percent':float(100*(1-h1/h0)),'feature_gain_percent':float(100*(1-f1/f0))},indent=2))
