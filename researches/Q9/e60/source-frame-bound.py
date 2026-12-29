"""Analytic prospective upper bound on output rotation perturbation, not actual A/B."""
from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;z=np.load(D/'private-input-neutral-left.npz');c=z['neutral_pose_reflect_parent'];r=z['static_rest_reflect_parent'];x=Rotation.from_matrix((c@np.swapaxes(r,-1,-2)).reshape(-1,3,3)).magnitude().reshape(-1,8)*180/np.pi
q0=Rotation.from_quat(z['neutral'].reshape(-1,4));q1=Rotation.from_quat(z['left'].reshape(-1,4));a=(q1*q0.inv()).magnitude().reshape(-1,8)*180/np.pi
report=[]
for j,k in enumerate(z['nodeids']):
 v=x[:,j];amp=a[:,z['pair_index'][j]]
 # Maximum geodesic rotation difference for equal-angle rotations whose axes
 # differ by at most phi = 4 asin(sin(theta/2)*sin(phi/2)).
 bound=np.degrees(4*np.arcsin(np.clip(np.sin(np.radians(amp)/2)*np.sin(np.radians(v)/2),0,1)))
 report.append({'target_node':int(k),'times_frame_diff_gt_025deg':int((v>.25).sum()),'frame_diff_max_deg':float(v.max()),'analytic_angle_output_difference_upper_bound_max_deg':float(bound.max()),'analytic_angle_output_difference_upper_bound_RMS_deg':float(np.sqrt(np.mean(bound*bound)))})
(D/'source-frame-bound.json').write_text(json.dumps({'scope':'source-only analytic possible difference bound, not candidate output/error. Actual frame asymmetry small, prospective role relevance limited.','rows':report},indent=2)+'\n')
print(json.dumps(report,indent=2))
