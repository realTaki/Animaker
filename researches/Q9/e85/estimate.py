"""Only sanitized rounded source actual 3D homologous points. No source path,
model/J/W/true joint/camera/held material data imports or reads."""
from pathlib import Path
import json,hashlib,time
import numpy as np
from hinge_math import *
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
t=time.monotonic();p=D/'private-dev-observations.npz'
assert sha(p)=='2dbd94e3ac8f1215d75c9937d84dbc1551eb41c892971d4849b7c0fa5a795562'
z=np.load(p);assert set(z.files)=={'neutral','posed'};X=z['neutral'];Y=z['posed'];assert X.shape==(2,48,3)and Y.shape==(3,2,48,3)
pa,na=static_line(X);pb,nb,k,fit=dynamic_line(X,Y,pa)
loo=[]
for omit in range(3):
    p0,n0,m,_=dynamic_line(X,np.delete(Y,omit,axis=0),pa)
    # Compare representative full B line point against line, not axial coordinates.
    loo.append({'left_out_dev_index':omit,'axis_angle_difference_from_full_deg':unsigned_angle(n0,nb),'full_B_representative_to_LOO_line_mm':line_distance(pb,p0,n0),'singular_values':m['singular_values'],'axial_null_ratio':m['axial_null_ratio']})
r={'scope':'A source actual rest facing support centers and world lateral direction; B same actual rest observations plus 3 actual dev observations and measured-parent/child rigid transforms, deliberately effective-rank2 common line. Weak axial origin only gauge nearest A geometric prior. Inputs only real rounded 3D material correspondences, membership oracle implicit in grouping. No native transforms, true source joint or held inputs.',
   'input_sha256':sha(p),'A':{'line_representative_m':pa.tolist(),'unit_axis':na.tolist(),'observed_rest_positions':96,'additional_dev_positions':0},
   'B':{'line_representative_m':pb.tolist(),'unit_axis':nb.tolist(),'observed_rest_positions':96,'additional_dev_positions':288,'effective_conditioning':k,'actual_dev_measured_rigid':fit,'leave_one_dev_pose_out_diagnostic':loo},'elapsed_s':time.monotonic()-t}
(D/'private-estimated-lines.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
