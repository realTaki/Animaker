"""Source-only excitation/rank from actual sanitized marker observations; no line solve."""
from qualify import *
z=np.load(D/'private-dev-observations.npz');rots=[];ang=[]
for Y in z['posed']:
 a=rigid(z['neutral'][0],Y[0])[0];b=rigid(z['neutral'][1],Y[1])[0];r=a.T@b;rots.append(r);ang.append(float(Rotation.from_matrix(r).magnitude()*180/np.pi))
sing=np.linalg.svd(np.vstack([np.eye(3)-r for r in rots]),compute_uv=False)
r={'observed_actual_dev_phases':DEV,'actual_relative_rotation_angle_deg':ang,'actual_relative_stacked_I_minus_R_sv':sing.tolist(),'observed_rank_two_strength':float(sing[1]),'observed_axial_null_ratio':float(sing[2]/sing[1]),'qualification':bool(min(ang)>5 and max(ang)>25 and sing[1]>.5 and sing[2]/sing[1]<.02),'scope':'No hinge axis/pivot solved, only data spectrum; actual rounded input marker trajectory Kabsch.'}
(D/'source-excitation.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
