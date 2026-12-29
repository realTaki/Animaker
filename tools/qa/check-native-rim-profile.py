"""Source-backed exact utility replay and separate actual native Willow section diagnosis.

Run from the isolated new files or canonical after merge, with external historical
role files and actual original private topology tables available. Never writes
to source or emits a candidate asset.
"""
from pathlib import Path
import argparse,sys,hashlib,json,time,runpy
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--qa-source',type=Path,required=True);p.add_argument('--manju',type=Path,required=True);p.add_argument('--willow',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--no-plot',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(a.repo/'base/fit'));sys.path.insert(0,str(a.qa_source));sys.dont_write_bytecode=True
from native_rim_profile import PolarRing,RadialHermiteProfile,adaptive_ring_plan,realize_profile,interpolate_ring_values,section_metrics,meridian_diagnostics,profile_mesh_rays
from posed_glb import PosedGLB
from patch_seam_audit import audit_join
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
T=time.monotonic();D=a.manju;HIST=runpy.run_path(str(D/'profile_base.py'))
old=HIST['M'];P=HIST['SRC'];assert sha(P)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
C=PosedGLB(D/'candidate-neck-bridge.glb');assert sha(D/'candidate-neck-bridge.glb')=='ccf4768156cd8c3e2554d6150ecd6fa3098d216a245e97c28e307505c806a1d3'
S=json.loads((D/'sampling-prefit.json').read_text());R=json.loads((D/'profile-diagnosis.json').read_text());FR=json.loads((D/'candidate-freeze.json').read_text())
lo=PolarRing(HIST['low'],HIST['bn'],HIST['O']);hi=PolarRing(HIST['up'],HIST['hn'],HIST['O'])
assert np.array_equal(lo.phase,HIST['bu'])and np.array_equal(hi.phase,HIST['hu'])
profile=RadialHermiteProfile(lo,hi,min_radius=.015,min_radial_normal_dot=.45,max_abs_radial_slope=.95)
plan=adaptive_ring_plan(profile,max_arc=.003,max_chord_error=.00015,max_turn_deg=12.,min_axial_gap=.00035)
assert np.array_equal(plan.t,S['sampledT'])and len(plan.phases)==len(S['ringAngleStations']) and all(np.array_equal(x,y)for x,y in zip(plan.phases,S['ringAngleStations']))
# Numeric exact comparison over actual source history support and truthful derivatives.
u=profile.support;tt=np.linspace(0,1,321);p0,v0=HIST['profile'](u,tt,True);p1,v1=profile.evaluate(u,tt,True)
dp=float(np.max(abs(p0-p1)));dv=float(np.max(abs(v0-v1)))
assert dp<=1e-14 and dv<=1e-14
# Actual exported native bridge primitive P/I exact, not only author output arrays.
ro={n:p for _,_,n,p in C.surfaces()};pr=ro['neck.local-bridge.old-carrier/0'];Praw=C.array(pr['attributes']['POSITION']);Fraw=C.triangles('neck.local-bridge.old-carrier/0',pr)
Pnew,Fnew,off=realize_profile(profile,plan,dtype=np.float32);assert np.array_equal(Pnew,Praw)and np.array_equal(Fnew,Fraw)
assert np.array_equal(off,FR['ringOffsets'])and np.array_equal(Pnew[:len(lo.points)],HIST['low'])and np.array_equal(Pnew[off[-2]:],HIST['up'])
# Existing source native categorical endpoint tuples. No automatic inference: caller converts to dense
# weights, uses new continuous field utility, then applies identical known old author stable top4.
ba=HIST['ba'];ha=HIST['ha'];bi=HIST['bi'];hr=HIST['hi'];K=len(old.doc['skins'][0]['joints'])
def effective(J,W):
    a=np.zeros((len(J),K))
    for k in range(4):np.add.at(a,(np.arange(len(J)),J[:,k].astype(int)),W[:,k])
    return a
dense=interpolate_ring_values(profile,plan,effective(ba['JOINTS_0'][bi],ba['WEIGHTS_0'][bi]),effective(ha['JOINTS_0'][hr],ha['WEIGHTS_0'][hr]))
ix=np.argsort(-dense,axis=1,kind='stable')[:,:4];w=np.take_along_axis(dense,ix,axis=1);w/=w.sum(1,keepdims=True)
ix[:len(bi)]=ba['JOINTS_0'][bi];w[:len(bi)]=ba['WEIGHTS_0'][bi];ix[off[-2]:]=ha['JOINTS_0'][hr];w[off[-2]:]=ha['WEIGHTS_0'][hr]
Jnative=C.array(pr['attributes']['JOINTS_0']);Wnative=C.array(pr['attributes']['WEIGHTS_0'])
assert np.array_equal(ix.astype('<u2'),Jnative)and np.array_equal(w.astype('<f4'),Wnative)
orig_intervals=S['longitudinalIntervals'];interval_diff=max(max(abs(x[k]*factor-y[kk])for k,kk,factor in [('min_axial_gap','axialGapMinMm',1e3),('max_arc','maxArcMm',1e3),('max_chord_error','maxChordErrorMm',1e3),('max_tangent_turn_deg','maxCumulativeTangentTurnDeg',1)])for x,y in zip(plan.intervals,orig_intervals))
ang_diff=float(np.max(abs(plan.angular_chord_errors*1000-S['actualAngularChordErrorMaxMm'])))
assert interval_diff<=1e-8 and ang_diff<=1e-8
md=meridian_diagnostics(profile,u,tt)
turn=np.percentile(md['total_tangent_turn_deg'],[0,50,95,100]);curv=np.percentile(md['curvature'],[50,95,100]);hist=R['actualNewWideContinuousProfile'];curv_err=float(np.max(abs(curv-hist['intrinsicCurvaturePerMeterP50P95Max'])));turn_err=float(np.max(abs(turn-hist['intrinsicTotalTangentTurnDegMinMedianP95Max'])));assert curv_err<1e-8 and turn_err<1e-8
sec=section_metrics(profile,u,np.linspace(0,1,9))
errors=[]
for x,y in zip(sec,hist['profileNativeSupportSections']):
    errors.extend(np.abs(np.array(x['width_depth'])*1000-y['actualContinuousProfileBBoxWidthDepthMm']).tolist())
    errors.extend(np.abs(np.array(x['bbox_center_xz'])*1000-y['actualBBoxCenterXZMm']).tolist())
    errors.append(abs(x['xz_area']*1e6-y['actualContinuousProfileXZAreaMm2']))
assert max(errors)<1e-8
bridge=next(p for p in C.parts()if p.name=='neck.local-bridge.old-carrier/0')
rep=profile_mesh_rays(profile,bridge.points,bridge.triangles,u,np.linspace(.0125,.9875,79),merge_distance=1e-6,det_epsilon=1e-14)
actual=R['actualNewProfileRepresentation'];raderr=float(np.max(abs(np.asarray(rep['error_mean_p50_p95_max'])*1000-actual['actualMatchedProfileAbsErrorMmMeanMedianP95Max'])))
assert rep['ray_count']==actual['actualDiagnosticRayCount'] and rep['single_hit_count']==actual['exactSingleHitCount'] and raderr<1e-9
# Reuse existing actual seam audit. Compact physical host, use its retained actual geometry normals;
# profile input geometric normals are independent of authored cap normals.
def geo(p,f):
    t=p[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);o=np.zeros_like(p)
    for k in range(3):np.add.at(o,f[:,k],n)
    return o/np.maximum(np.linalg.norm(o,axis=1)[:,None],1e-30)
def compact(points,faces,ids):
    q,iv=np.unique(points,axis=0,return_inverse=True);f=iv[faces];r=iv[ids];used=np.unique(f);res=np.full(len(q),-1,int);res[used]=np.arange(len(used));return q[used],res[f],res[r]
seams={}
for side,pp,ff,rid,bri in [('lower',HIST['bp'],HIST['Bf'],bi,np.arange(len(bi))),('upper',HIST['physicalH'],HIST['physicalF'],HIST['ii'][hr],np.arange(off[-2],off[-1]))]:
    q,f,r=compact(pp,ff,rid);p2=Praw.astype(float);f2=Fraw
    z=audit_join(q,f,geo(q,f),p2,f2,geo(p2,f2),r,bri,position_tolerance=1e-7,units='m')
    seams[side]={'actual_rim_vertices':z['rimVertices'],'actual_position_gap_max':z['maxPositionGap'],'opposite_halfedges':z['allHalfEdgesOpposite'],'actual_physical_dihedral_deg':z['metrics']['physicalDihedralDeg'],'host_adjacent_interior_dihedral_deg':z['metrics']['aAdjacentInteriorDihedralDeg'],'bridge_adjacent_interior_dihedral_deg':z['metrics']['bAdjacentInteriorDihedralDeg']}
    assert z['positionCompatible'] and z['allHalfEdgesOpposite']
manju={'source_sha256':sha(P),'native_candidate_sha256':sha(D/'candidate-neck-bridge.glb'),'actual_profile_source_sha256':sha(D/'profile_base.py'),'actual_sampling_source_sha256':sha(D/'prefit_sampling.py'),'actual_sampling_receipt_sha256':sha(D/'sampling-prefit.json'),
  'continuous_point_max_delta_m':dp,'continuous_derivative_max_delta_m_per_t':dv,'actual_plan_t_and_anglestations_exact':True,'ring_counts':list(map(len,plan.phases)),'actual_native_bridge_V':len(Praw),'actual_native_bridge_T':len(Fraw),'actual_native_P_I_J_W_exact':True,'actual_both_native_rim_P_J_W_exact':True,'sampled_interval_metrics_max_diff_mm_or_deg':interval_diff,'angular_chord_max_diff_mm':ang_diff,'intrinsic_curvature_summary_max_diff_per_m':curv_err,'intrinsic_turn_summary_max_diff_deg':turn_err,'actual_section_metrics_max_diff_mm_or_mm2':max(errors),'actual_profile_mesh_ray':rep,'actual_profile_mesh_ray_metric_max_diff_mm':raderr,'actual_intrinsic_meridian_turn_deg_min_p50_p95_max':turn.tolist(),'actual_intrinsic_meridian_curvature_per_m_p50_p95_max':curv.tolist(),'actual_intrinsic_min_curvature_radius_mm':1000*md['minimum_radius'],'actual_discrete_seams':seams,'physical_and_art_scope':'Exact replay of original successful local connector, not a new pose/contact or art gate. Existing source actual role study validation retained.'}
# Independent actual Willow earlier shared body B (real 36x22 native bare leg).
assert sha(a.willow)=='1b041f29e07912f61dbb8c2a8337e2854e0eedecf2f4a58c9b70f9d9e56a4fbf'
W=PosedGLB(a.willow);wp=next(p for _,_,n,p in W.surfaces()if n=='Bare leg l/0');raw=W.array(wp['attributes']['POSITION']);f=W.triangles('Bare leg l/0',wp);assert len(raw)==851 and len(f)==1584
rings=raw.reshape(23,37,3);assert np.array_equal(rings[:,0,:],rings[:,-1,:]);r0,r1,rm=4,6,5
ids=np.arange(len(raw)).reshape(23,37);ids0,ids1=ids[r0,:36],ids[r1,:36]
# Outward native one-sided neighbor normals from actual retained bands 3–4 and 6–7.
def adjacent_normal(i,j,k):
    chosen=f[np.all(np.isin(f,np.r_[ids[i],ids[j]]),axis=1)];assert len(chosen)==72
    q,iv=np.unique(raw,axis=0,return_inverse=True);g=iv[chosen];n=geo(q,g)
    return n[iv[ids[k,:36]]]
o=np.mean([((rings[k,:36][:,[0,2]].min(0)+rings[k,:36][:,[0,2]].max(0))/2)for k in (r0,r1)],axis=0)
low=PolarRing(raw[ids0],adjacent_normal(3,4,r0),o);high=PolarRing(raw[ids1],adjacent_normal(6,7,r1),o)
wprof=RadialHermiteProfile(low,high,min_radius=.015,min_radial_normal_dot=.45,max_abs_radial_slope=.95)
# Compare actual original middle ring, no fit, only observed native source sections.
src_phys,src_iv=np.unique(raw,axis=0,return_inverse=True)
mid=PolarRing(rings[rm,:36],geo(src_phys,src_iv[f])[src_iv[ids[rm,:36]]],o)
s=wprof.support;rt=(float(rings[rm,0,1])-float(rings[r0,0,1]))/(float(rings[r1,0,1])-float(rings[r0,0,1]))
actualmid=mid.sample(s).points;pred=wprof.evaluate(s,rt)[0]
radial=np.linalg.norm((pred-actualmid)[:,[0,2]],axis=1)*1000
wsec=section_metrics(wprof,s,[0,rt,1])
def measured(ring):
    q=ring[:,[0,2]];lo=q.min(0);hi=q.max(0);area=abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))/2
    return {'width_depth_mm':((hi-lo)*1000).tolist(),'bbox_center_xz_mm':((hi+lo)*500).tolist(),'xz_area_mm2':float(area*1e6)}
wm=meridian_diagnostics(wprof,s,np.linspace(0,1,81))
willow={'actual_source_sha256':sha(a.willow),'part':'Bare leg l/0','actual_native_rows':[r0,rm,r1],'actual_native_rows_total':23,'actual_native_phase_per_row':36,'actual_native_mesh_V_T':[len(raw),len(f)],'actual_adjacent_host_normals':'retained actual native side triangles rows3–4 and6–7, not common stored normals','native_middle_t':rt,
 'actual_original_sections':[measured(rings[k,:36])for k in (r0,rm,r1)],'actual_profile_sections':[{'t':q['t'],'width_depth_mm':(np.array(q['width_depth'])*1000).tolist(),'bbox_center_xz_mm':(np.array(q['bbox_center_xz'])*1000).tolist(),'xz_area_mm2':q['xz_area']*1e6}for q in wsec],
 'actual_middle_ring_radial_error_mm_mean_p50_p95_max':np.r_[radial.mean(),np.percentile(radial,[50,95,100])].tolist(),'actual_intrinsic_meridian_turn_deg_min_p50_p95_max':np.percentile(wm['total_tangent_turn_deg'],[0,50,95,100]).tolist(),'scope':'Separate real preexisting native design mesh; no fitting or generated role. Comparison to original actual middle section, not observation-to-anatomical-truth.'}
out={'scope':'Actual source-backed exact utility replay and separate native section observation; no new GLB or source asset; no production shape claim.','manju':manju,'willow':willow,'elapsed_seconds':time.monotonic()-T}
(a.out/'native-replay-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
# Source-safe metric plot uses actual measured section widths/centers and own
# analytic profile; no raw proprietary vertices or new-model visualization.
if a.no_plot:sys.exit(0)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
mt=np.array([q['t']for q in sec])
for k,label in ((0,'width'),(1,'depth')):ax[0].plot(mt,[q['width_depth'][k]*1000 for q in sec],'.-',label=label)
ax[0].set(title='Manju: exact native connector profile',xlabel='axial parameter t',ylabel='XZ bbox size (mm)');ax[0].legend();ax[0].grid(alpha=.2)
tt0=np.array([0,rt,1])
for k,l in ((0,'width'),(1,'depth')):ax[1].plot(tt0,[q['width_depth_mm'][k]for q in willow['actual_original_sections']],'o-',label=f'Actual native {l}');ax[1].plot(tt0,[q['width_depth_mm'][k]for q in willow['actual_profile_sections']],'x--',label=f'Profile {l}')
ax[1].set(title='Willow: actual middle-ring diagnostic, no fit',xlabel='axial parameter t',ylabel='XZ bbox size (mm)');ax[1].legend(fontsize=8);ax[1].grid(alpha=.2)
fig.suptitle('Native profile readback · not model artistry or source reconstruction')
fig.savefig(a.out/'actual-native-profile-diagnostic.png',dpi=150)

# Actual source native geometry shown as wire/clay only, not a new candidate.
fig=plt.figure(figsize=(12,4.2),constrained_layout=True)
ax=fig.add_subplot(131,projection="3d")
pv=Praw*1000.;z0=pv[:,1].min();ax.plot_trisurf(pv[:,0],pv[:,2],pv[:,1]-z0,triangles=Fraw,color="#cfd5d3",edgecolor="#758b88",linewidth=.2,alpha=.85)
for end_ids,color in ((np.arange(off[1]),"#226d9a"),(np.arange(off[-2],off[-1]),"#d76b3c")):
    v=pv[np.r_[end_ids,end_ids[0]]];ax.plot(v[:,0],v[:,2],v[:,1]-z0,color=color,lw=2.1)
ax.set(title="Actual Manju native neck bridge",xlabel="X mm",ylabel="Z mm",zlabel="axis mm");ax.set_box_aspect((np.ptp(pv[:,0]),np.ptp(pv[:,2]),np.ptp(pv[:,1])));ax.view_init(elev=18,azim=38)
ax=fig.add_subplot(132,projection="3d");chosen=f[np.all(np.isin(f,ids[3:8].ravel()),axis=1)];used=np.unique(chosen);iv=np.full(len(raw),-1,int);iv[used]=np.arange(len(used));p2=raw[used]*1000.;F2=iv[chosen];z0=p2[:,1].min()
ax.plot_trisurf(p2[:,0],p2[:,2],p2[:,1]-z0,triangles=F2,color="#d8dedc",edgecolor="#7a8d8c",linewidth=.25,alpha=.75)
for k,color in [(4,"#226d9a"),(5,"#d99b31"),(6,"#d76b3c")]:
    v=rings[k]*1000.;ax.plot(v[:,0],v[:,2],v[:,1]-z0,color=color,lw=2.1)
ax.set(title="Actual Willow native leg rows 3–7",xlabel="X mm",ylabel="Z mm",zlabel="axis mm");ax.set_box_aspect((np.ptp(p2[:,0]),np.ptp(p2[:,2]),np.ptp(p2[:,1])));ax.view_init(elev=17,azim=42)
ax=fig.add_subplot(133)
oldmid=np.vstack((actualmid,actualmid[:1]))*1000.;newmid=np.vstack((pred,pred[:1]))*1000.
ax.plot(oldmid[:,0],oldmid[:,2],color="#d99b31",lw=2,label="Actual native ring5")
ax.plot(newmid[:,0],newmid[:,2],"--",color="#226d9a",lw=1.6,label="Hermite only (not a new mesh)")
ax.set_aspect("equal");ax.set(title="Unfitted middle section",xlabel="X mm",ylabel="Z mm");ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle("Actual original role meshes and section diagnostic · no new candidate or art claim")
fig.savefig(a.out/"actual-native-rim-geometry.png",dpi=160)
