"""Source-only observations and acquisition roster; no holdout and no fit."""
from source import *
import itertools,platform,time
t0=time.perf_counter();C,P,F,owner=read_actual_source();T=P[F];N,area=normal(T)
ys=np.linspace(-25,65,13);s=side_outline(T[owner],ys);curv=np.r_[0,np.abs(np.diff(s,n=2)),0]
def best(lo,hi):
    choices=[]
    for c in itertools.combinations(range(lo+1,hi),2):
        if np.max(np.diff([lo,*c,hi]))<=3:choices.append((float(curv[list(c)].sum()),c))
    assert choices
    return sorted(choices,key=lambda a:(-a[0],a[1]))[0][1]
A=np.array([0,2,4,6,8,10,12]); B=np.array([0,*best(0,6),6,*best(6,12),12])
# Exactly these two acquisition rosters, no other posterior depth rays sampled now.
obs={}; fit={}
for arm,ids in [('A',A),('B',B)]:
    q=np.array([(x,ys[j]) for j in ids for x in (-15,0,15)],float)
    rr=[]
    for v in q:
        i,d,w=ray_first(T,v)
        rr.append({'xy_mm':v.tolist(),'actual_depth_mm':d,'native_face':i,'correct_source_positive_back':bool(i>=0 and owner[i] and N[i,2]>0 and d is not None and d>0),'barycentric':w})
    obs[arm]={'indices':ids.tolist(),'rows_mm':ys[ids].tolist(),'score':float(curv[ids].sum()),'actual_rays':rr,'rank':int(np.linalg.matrix_rank(design(q))),'condition':float(np.linalg.cond(design(q)))}
    fit[arm+'_q']=q;fit[arm+'_z']=np.array([r['actual_depth_mm'] for r in rr],float)
base=np.flatnonzero((abs(T[:,:,0])<=15).all(1)&(T[:,:,1]>=-25).all(1)&(T[:,:,1]<=65).all(1)&(N[:,2]>0)&(T.mean(1)[:,2]>0)&owner)
ids=[]
for i in base:
    q=T[i].mean(0);j,d,_=ray_first(T,q[:2])
    if j==i or (j>=0 and abs(d-q[2])<=1e-7):ids.append(int(i))
ids=np.asarray(ids,int);vid=np.unique(F[ids]);f=np.searchsorted(vid,F[ids]);xy=P[vid,:2].copy()
top=topology(f,len(vid));ov=overlap(xy[f])
feature_indices=sorted(sorted(range(1,12),key=lambda j:(-curv[j],j))[:2])
gates={
'actual side outline variation>=3mm and finite second difference>=.25mm':bool(np.ptp(s)>=3 and curv.max()>=.25),
'B distinct >=2 replaced rows and curvature score gain>=.25mm':bool(len(set(B)-set(A))>=2 and curv[B].sum()-curv[A].sum()>=.25),
'actual 21 left owner posterior ray hits both with rank9 condition<=100':all(len(r['actual_rays'])==21 and all(x['correct_source_positive_back'] for x in r['actual_rays']) and r['rank']==9 and r['condition']<=100 for r in obs.values()),
'actual native chart >=30T >=24V connected oriented disk':bool(len(ids)>=30 and len(vid)>=24 and top['face_connected'] and top['boundary_loops']==1 and top['boundary_degree2'] and top['Euler']==1 and top['nonmanifold_edges']==0 and top['same_directed_edges']==0),
'positive projected native triangle winding and no XY overlap':bool(np.all(N[ids,2]>0) and ov['pair_count']==0)}
np.savez_compressed('observations-private.npz',**fit,chart_xy=xy,chart_F=f,source_face_ids=ids,source_vertex_ids=vid,feature_indices=np.array(feature_indices,int))
emit('source-qualification.json',{'scope':'source-only real same CC0 source; no new held depths or fitted model; same visible side silhouette both, B uses it for acquisition placement','host':platform.node(),'exact_origin_joint_mm':(C*1000).tolist(),'actual_native_chart':top,'native_chart_overlap':ov,'initial_chart_faces':len(base),'side_lattice_y_mm':ys.tolist(),'actual_side_silhouette_posterior_extent_mm':s.tolist(),'actual_abs_second_difference_mm':curv.tolist(),'feature_indices':feature_indices,'arms':obs,'gates':gates,'qualified':all(gates.values()),'sanitized_observations_sha':sha('observations-private.npz'),'wall_seconds':time.perf_counter()-t0})
print(json.dumps({'gates':gates,'chart':top,'overlap':ov,'A_rows':obs['A']['rows_mm'],'B_rows':obs['B']['rows_mm'],'A_B_score':[obs[a]['score'] for a in 'AB'],'A_B_rank_cond':[(obs[a]['rank'],obs[a]['condition']) for a in 'AB'],'actual_side_silhouette_range_mm':float(np.ptp(s)),'feature_indices':feature_indices},indent=2))
