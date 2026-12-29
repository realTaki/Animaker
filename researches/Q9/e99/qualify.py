"""Source-only qualify. No held sampling and no 9-coefficient fit."""
from common import *
import time,platform
t0=time.perf_counter();C,P,F=read_source();T=P[F];N,area=normal(T)
train=np.array([(x,y) for y in (-35,-25,-15,0,15,25,35) for x in (-15,0,15)],float)
obs=[]
for q in train:
    i,d,w=ray_first(T,q)
    obs.append({'x_mm':float(q[0]),'y_mm':float(q[1]),'actual_first_hit_mm':d,'native_face_id':i,'barycentric':w,'front_facing':bool(i>=0 and N[i,2]>0)})
# Source-native chart uses genuine complete triangles only; chart Pxy / I explicit oracle.
base=np.flatnonzero((np.max(np.abs(T[:,:,:2]),axis=1)<=np.array([15,35])).all(1)&(N[:,2]>1e-10)&(T.mean(1)[:,2]>0))
ids=[]
for i in base:
    q=T[i].mean(0)
    j,d,w=ray_first(T,q[:2])
    if j==i or (j>=0 and abs(d-q[2])<=1e-7):ids.append(int(i))
ids=np.asarray(ids,int);vid=np.unique(F[ids]);f=np.searchsorted(vid,F[ids]);xy=P[vid,:2].copy()
top=topology(f,len(vid));ov=overlap(xy[f])
ranks={a:{'rank':int(np.linalg.matrix_rank(design(train,a))),'condition':float(np.linalg.cond(design(train,a)))} for a in 'AB'}
y00=np.array([r['actual_first_hit_mm'] for r in obs],float).reshape(7,3)
gap=y00[:,0]-y00[:,2]
gates={
'21 genuine front-facing source observations':len(obs)==21 and all(x['front_facing'] and x['actual_first_hit_mm'] is not None and x['actual_first_hit_mm']>0 for x in obs),
'nontrivial native asymmetry changing sign and range >=4 mm':bool(gap.min()<-.5 and gap.max()>.5 and np.ptp(gap)>=4),
'both designs full rank9 <=100 condition':all(r['rank']==9 and r['condition']<=100 for r in ranks.values()),
'same real native front-visible chart >=30T >=24V connected oriented single disk':len(ids)>=30 and len(vid)>=24 and top['face_connected'] and top['boundary_loops']==1 and top['boundary_degree2'] and top['Euler']==1 and top['nonmanifold_edges']==0 and top['same_directed_edges']==0,
'positive projected facet winding and actual nonoverlap':bool(np.all(N[ids,2]>1e-10) and ov['pair_count']==0)
}
# Fit never receives source z or source hidden P, other than 21 first-hit observations.
np.savez_compressed('source-observation-private.npz',train_xy=train,train_z=y00.ravel(),chart_xy=xy,chart_F=f,source_face_ids=ids,source_vertex_ids=vid)
emit('source-qualification.json',{'scope':'actual source qualification only; no held ray acquisition, no model fit','source':sha('input/native-geometry.npz'),'origin_joint_mm':(C*1000).tolist(),'native_total':{'V':len(P),'T':len(F)},'actual_train_observations':obs,'depth_range_mm':y00.min().item(), 'depth_max_mm':y00.max().item(),'left_right_gap_mm':gap.tolist(),'rank':ranks,'chart':top,'chart_initial_eligible_faces':len(base),'chart_first_visible_faces':len(ids),'chart_overlap':ov,'source_vertex_chart_xy_extent_mm':[xy.min(0).tolist(),xy.max(0).tolist()],'gates':gates,'qualified':all(gates.values()),'sanitized_fit_sha':sha('source-observation-private.npz'),'wall_s':time.perf_counter()-t0,'host':platform.node()})
print(json.dumps({'gates':gates,'source_chart':top,'overlap':ov,'rank':ranks,'left_right_gap_mm':gap.tolist(),'fit_sha':sha('source-observation-private.npz'),'wall_s':time.perf_counter()-t0},indent=2))
