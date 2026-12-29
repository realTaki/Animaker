"""Geometry-only source roster + source donor motion qualification. No prediction or held W/pose read."""
from common import *
import argparse,time
ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('out',type=Path);a=ap.parse_args();D=a.out;pr=D/'private';pr.mkdir(exist_ok=True,mode=0o700)
t0=time.monotonic();m,n,name,p,rawids,P,F,V,G,iv,owner,joints,ibm=geometry(a.source);geom_time=time.monotonic()-t0
Q=[];donor=[];allA=[];allB=[];ad=[];bd=[];ag=[];be=[];risk=[];riskB=[];rows=[];gtime=0.;etime=0.
for k,N,T in [(1,995,1974),(2,666,1330)]:
 ids=np.where(owner==k)[0];f=G[owner[G[:,0]]==k];assert len(ids)==N and len(f)==T;local=np.searchsorted(ids,f);assert np.array_equal(ids[local],f)
 key=sorted(range(N),key=lambda i:(hashlib.sha256(f'{SEED}|{k}|{ids[i]}'.encode()).digest(),int(ids[i])));d=np.asarray(sorted(key[:N//3]));q=np.asarray(sorted(key[N//3:]));ds=ids[d];qs=ids[q];assert len(set(ds)&set(qs))==0
 start=time.monotonic();x=V[ids]*1000.;E=cdist(x[q],x[d]);assert np.min(E)>0.;ex=np.argsort(E,axis=1,kind='stable')[:,:4];A=ds[ex];ea=np.take_along_axis(E,ex,axis=1);etime+=time.monotonic()-start
 start=time.monotonic();es=np.unique(np.sort(np.vstack([local[:,[0,1]],local[:,[1,2]],local[:,[2,0]]]),axis=1),axis=0);L=np.linalg.norm(x[es[:,0]]-x[es[:,1]],axis=1);assert L.min()>0
 graph=coo_matrix((L,tuple(es.T)),shape=(N,N)).tocsr();gd=dijkstra(graph,directed=False,indices=d)[:,q].T;assert np.isfinite(gd).all() and np.min(gd-E)>=-1e-9;gx=np.argsort(gd,axis=1,kind='stable')[:,:4];B=ds[gx];gb=np.take_along_axis(gd,gx,axis=1);ga=np.take_along_axis(gd,ex,axis=1);eb=np.take_along_axis(E,gx,axis=1);gtime+=time.monotonic()-start
 # Independently check exact deterministic sorted nearest lists (distance + lower global unique ID).
 assert all(np.array_equal(A[i],ds[np.lexsort((ds,E[i]))[:4]]) and np.array_equal(B[i],ds[np.lexsort((ds,gd[i]))[:4]]) for i in range(len(q)))
 shortcutA=(ea<=3)&(ga>=15)&(ga>=5*ea);shortcutB=(eb<=3)&(gb>=15)&(gb>=5*eb);r=shortcutA.any(1)
 Q.extend(qs);donor.extend(ds);allA.extend(A);allB.extend(B);ad.extend(ea);bd.extend(gb);ag.extend(ga);be.extend(eb);risk.extend(r);riskB.extend(shortcutB.any(1))
 rows.append({'owner':k,'physical_vertices':N,'source_T':T,'donors':len(d),'queries':len(q),'risk_queries':int(r.sum()),'A_shortcut_slots':int(shortcutA.sum()),'B_shortcut_slots':int(shortcutB.sum()),'B_any_shortcut_queries':int(shortcutB.any(1).sum()),'neighbor_lists_differ_queries':int(np.any(A!=B,axis=1).sum()),'A_direct_mm_median':float(np.median(ea)),'B_graph_mm_median':float(np.median(gb)),'A_shortcut_min_geo_ratio':float(np.min((ga/ea)[shortcutA]))if shortcutA.any()else None,'graph_min_minus_euclidean_mm':float(np.min(gd-E))})
Q,donor,allA,allB,ad,bd,ag,be,risk,riskB=map(np.asarray,(Q,donor,allA,allB,ad,bd,ag,be,risk,riskB));assert len(set(Q)&set(donor))==0 and np.array_equal(np.sort(np.r_[Q,donor]),np.where(np.isin(owner,[1,2]))[0]);assert np.all(owner[allA]==owner[Q,None]) and np.all(owner[allB]==owner[Q,None]);assert all(len(set(x))==4 for x in np.vstack([allA,allB]));assert len(donor)==553 and len(Q)==1108
np.savez_compressed(pr/'geometry-roster.npz',queries=Q,donors=donor,owner=owner,raw_group_inverse=iv,A=allA,B=allB,ad=ad,bd=bd,A_graph=ag,B_euclid=be,risk=risk,riskB=riskB)
# Read donor W only, using explicit raw accessor subset. No query W or posed Q during this phase.
wd,dup,donor_raw_N=weight_subset(m,p,rawids,iv,donor,joints);assert np.max(abs(wd.sum(1)-1))<=1e-12;dix=np.full(len(V),-1,int);dix[donor]=np.arange(len(donor));assert np.min(dix[np.r_[allA.ravel(),allB.ravel()]])>=0
poses_n,poses=pose_roster(m);ds=[];err=0.;rest=None
for label,turn in poses.items():
 mat=matrices(m,joints,ibm,turn);v=lbs(V[donor],wd,mat);vv=direct_lbs(V[donor],wd,mat);err=max(err,float(np.max(abs(v-vv))))
 if label=='rest':rest=v
 else:ds.append(np.linalg.norm(v-rest,axis=1)*1000.)
Dmove=np.asarray(ds);near=np.concatenate((dix[allA],dix[allB]),1);mx=Dmove[:,near].max(2);active=np.max(mx,axis=0)>=2;motion={}
for row in rows:
 k=row['owner'];sel=(owner[Q]==k)&risk;cnt=int(sel.sum());row['risk_donor_actual_motion']={'risk_n':cnt,'fraction_with_union_near_actual_donor_max_ge2mm':float(active[sel].mean())if cnt else 0.,'median_max_near_donor_mm_each_pose':np.median(mx[:,sel],axis=1).tolist()if cnt else [0.]*4,'max_donor_motion_mm':float(np.max(mx[:,sel]))if cnt else 0.};motion[k]=row['risk_donor_actual_motion']
M=matrices(m,joints,ibm);gate={'source_native_geometry_and_binding':True,'identical_exact_group_disjoint_split':True,'query_donor_minimum_and_exact_K4':True,'geometry_shortcut_risk_minimum':int(risk.sum())>=25 and all(r['risk_queries']>=5 for r in rows),'donor_native_duplicate_W_and_LBS':dup<=1e-8 and err<=1e-7,'actual_donor_motion_support':all(v['fraction_with_union_near_actual_donor_max_ge2mm']>=.8 and sum(d>=1 for d in v['median_max_near_donor_mm_each_pose'])>=2 for v in motion.values())}
# Donor W not saved externally; geometry roster only, aggregate stats.
rec={'source_sha256':SOURCE_SHA,'source_native_geometry_scope':'original bind-local POSITION and indexed triangles; no W-derived rendered coordinates in input','source_total_hair_T':len(F),'source_owners_total':int(owner.max()),'target_owners':rows,'targets_physical_count':len(Q)+len(donor),'donors':len(donor),'held_queries':len(Q),'risk_queries':int(risk.sum()),'candidate_not_run':True,'query_W_read':False,'query_posed_points_read':False,'exact_source_original_raw_donor_count':donor_raw_N,'donor_normalized_duplicate_max_error':dup,'donor_independent_lbs_max_error_m':err,'native_bind_matrix_spread_max':float(np.max(np.ptp(M,axis=0))),'source_native_authored_clips':0,'diagnostic_actual_root_names':poses_n,'private_roster_sha256':sha(pr/'geometry-roster.npz'),'timing_seconds':{'geometry':geom_time,'A_euclidean_neighbor_compute':etime,'B_graph_neighbor_compute':gtime,'qualification_total':time.monotonic()-t0},'gates':gate,'qualified':all(gate.values())}
dump(D/'qualification.json',rec);print(json.dumps(rec,indent=2),flush=True)
