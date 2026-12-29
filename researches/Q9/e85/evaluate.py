"""Read true native source only after A/B estimates sealed. Both predictions
consume the same held actual observed parent transform and distal rotation only."""
from qualify import D,S,sha,PosedGLB,OWNER,GROUPS,DEV_CLIP,DEV,HELD,rounded,parts
from hinge_math import *
import hashlib,json,time
def stats(x):
 x=np.asarray(x,float);return {'RMS':float(np.sqrt(np.mean(x*x))),'max':float(x.max())}
def proper(w):
 u,_,v=np.linalg.svd(w[:3,:3]);r=u@v;assert np.linalg.det(r)>.999;return r
t0=time.monotonic();assert sha(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
g=PosedGLB(S);N={v.get('name'):i for i,v in enumerate(g.nodes)};pr=N[GROUPS[0]];ch=N[GROUPS[1]];assert g.parent[ch]==pr
x=np.load(D/'private-dev-observations.npz');X=x['neutral'];ident=np.load(D/'private-marker-identity.npz');marks=ident['marker'];probes=ident['probe'];assert marks.shape==(2,48)and probes.shape==(2,32)
P=parts(g);assert np.array_equal(X,rounded(P[marks]));probe_R=rounded(P[probes[1]])
pred=json.loads((D/'private-estimated-lines.json').read_text());A,B={a:(np.asarray(pred[a]['line_representative_m']),np.asarray(pred[a]['unit_axis']))for a in 'AB'}.values()
# True original author source rest joint and genuine authored relative axis.
world=g.world();truth=world[ch][:3,3]
channel=next(c for c in g.clip(DEV_CLIP)['channels']if c['target']['node']==ch and c['target']['path']=='rotation');raw=g.array(g.clip(DEV_CLIP)['samplers'][channel['sampler']]['output']);R=Rotation.from_quat(raw);delta=(R*R[0].inv()).as_rotvec();_,_,v=np.linalg.svd(delta,full_matrices=False);n=unit(proper(world[pr])@v[0])
outfit={}
for a,(center,axis) in [('A',A),('B',B)]:
    outfit[a]={'true_authored_rest_axis_error_deg':unsigned_angle(axis,n),'true_authored_rest_pivot_perpendicular_line_distance_mm':line_distance(truth,center,axis),'representative_3D_error_mm_DESCRIPTIVE_axial_gauge_not_identified':float(np.linalg.norm(center-truth)*1000)}
held=[];stock=[];vis=[];roster=[];flat=np.r_[marks.ravel(),probes.ravel()]
for c,ph in [(None,0),*[(DEV_CLIP,z)for z in DEV],*HELD]:
    p=parts(g,c,ph);tm=0 if c is None else g.clip_length(c)*ph
    stock.append(p[flat].astype('<f4'));roster.append({'clip':c,'phase':ph,'time':tm})
    if (c,ph) not in HELD:continue
    Y=rounded(p[marks])
    a,t,R,_unused_distal_translation,s,S0,e,E=transforms(X,Y)
    actual=p[probes[1]]
    row={'clip':c,'phase':ph,'time':tm,'actual_held_measured_parent_and_distal_rigid_RMS_mm':[stats(e)['RMS'],stats(E)['RMS']],
         'actual_held_measured_parent_and_distal_rigid_max_mm':[stats(e)['max'],stats(E)['max']],
         'actual_held_measured_parent_and_distal_condition':[float(s[0]/s[-1]),float(S0[0]/S0[-1])],
         'actual_observed_relative_rotation_deg':float(Rotation.from_matrix(R).magnitude()*180/np.pi),'arm':{}}
    for label,(center,axis) in [('A',A),('B',B)]:
        Q,th=project_relative_rotation(R,axis)
        # Neither arm receives measured distal translation. Parent transform, distal angle from measured R only.
        local=(probe_R-center)@Q.T+center;prediction=local@a.T+t
        err=np.linalg.norm(prediction-actual,axis=1)*1000
        row['arm'][label]={'actual_independent_32_distal_probe_error_mm':stats(err),'projected_actual_relative_rotation_angle_deg':float(th*180/np.pi),'rotation_projection_error_deg':float(Rotation.from_matrix(Q.T@R).magnitude()*180/np.pi)}
    held.append(row)
    # True native author world line at this posed source state is for visualization only.
    w=g.world(moved=g._at_time(c,tm));true_pose=w[ch][:3,3];native_parent_delta=proper(w[pr])@proper(world[pr]).T
    vis.append({'clip':c,'phase':ph,'true_native_pivot':true_pose.tolist(),'true_native_axis':(native_parent_delta@n).tolist(),'A_point':(a@A[0]+t).tolist(),'A_axis':(a@A[1]).tolist(),'B_point':(a@B[0]+t).tolist(),'B_axis':(a@B[1]).tolist()})
agg={a:{'held_probe_error_mm':{'RMS':float(np.sqrt(np.mean([r['arm'][a]['actual_independent_32_distal_probe_error_mm']['RMS']**2 for r in held]))),'max':max(r['arm'][a]['actual_independent_32_distal_probe_error_mm']['max']for r in held)}}for a in 'AB'}
qa,kq=pred['B']['effective_conditioning'],pred['B']['leave_one_dev_pose_out_diagnostic']
gates={
 'G1_actual_source_custody_and_qualified_observed_material':pred['input_sha256']==sha(D/'private-dev-observations.npz') and all(r['actual_held_measured_parent_and_distal_rigid_RMS_mm'][i]<=.15 and r['actual_held_measured_parent_and_distal_rigid_max_mm'][i]<=.3 and r['actual_held_measured_parent_and_distal_condition'][i]<=100 for r in held for i in range(2)) and sha(D/'private-marker-identity.npz')=='a623f0915845c4984fc8881eea79fb84d4c05dbfaef85a9810e1fe7a6fee4a04',
 'G2_B_near_hinge_rank2_and_LOO_stability':qa['effective_rank']==2 and qa['singular_values'][1]>=.5 and qa['axial_null_ratio']<=.02 and all(r['axis_angle_difference_from_full_deg']<=1 and r['full_B_representative_to_LOO_line_mm']<=2 for r in kq),
 'G3_B_true_native_author_line_accuracy':outfit['B']['true_authored_rest_axis_error_deg']<=1 and outfit['B']['true_authored_rest_pivot_perpendicular_line_distance_mm']<=2,
 'G4_B_new_held_actual_distal_probe_accuracy':agg['B']['held_probe_error_mm']['RMS']<=2 and agg['B']['held_probe_error_mm']['max']<=5}
a,b=outfit['A'],outfit['B'];ar=a['true_authored_rest_axis_error_deg'];br=b['true_authored_rest_axis_error_deg'];ap=a['true_authored_rest_pivot_perpendicular_line_distance_mm'];bp=b['true_authored_rest_pivot_perpendicular_line_distance_mm'];aa=agg['A']['held_probe_error_mm']['RMS'];bb=agg['B']['held_probe_error_mm']['RMS']
comp={'C1_axis_50pct_and_1deg_gain':br<=.5*ar and ar-br>=1,
 'C2_perpendicular_line_50pct_and_3mm_gain':bp<=.5*ap and ap-bp>=3,
 'C3_held_probe_50pct_and_2mm_gain_and_each_noninferior':bb<=.5*aa and aa-bb>=2 and all(r['arm']['B']['actual_independent_32_distal_probe_error_mm']['RMS']<=r['arm']['A']['actual_independent_32_distal_probe_error_mm']['RMS']+.10 for r in held)}
out={'scope':'Native known source W membership marked oracle for real material correspondence groups; fit no source joint transforms or true pivot. Known lateral prior. Actual author rest point and motion axis evaluator only after freeze. Same held observed parent rigid pose and distal rotation only, independent 32 distal probe material points, no trajectory forecast/rig or geometry edit, no 3D detector/capture/causal ground truth. Axial origin not identified.','true_source_line_metrics':outfit,'actual_held':held,'actual_held_aggregate':agg,'B_conditioning':qa,'B_loo_diagnostic':kq,'absolute_gates_before_stock':gates,'comparative_gates':comp,'elapsed_s':time.monotonic()-t0}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n')
np.savez_compressed(D/'private-stock-expect.npz',markers=flat,world=np.asarray(stock))
(D/'private-line-visual.json').write_text(json.dumps({'true_rest':truth.tolist(),'true_axis':n.tolist(),'A':{'point':A[0].tolist(),'axis':A[1].tolist()},'B':{'point':B[0].tolist(),'axis':B[1].tolist()},'held':vis},indent=2)+'\n')
print(json.dumps(out,indent=2))
