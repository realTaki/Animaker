"""Two matched inverse commands using only pure decoder/labels and blind actual measured feature rows."""
from inverse_solver import *
q=J(D/'held-source-qualification.json');assert q['qualified']
r=J(D/'calibration-freeze.json');W=np.load(D/'B-ridge-model.npy',allow_pickle=False);assert H(D/'B-ridge-model.npy')==r['B_map_sha256']
m=Cache();out=[]
for s in J(D/'held-measurements.json')['cases']:
 x=np.asarray(s['feature']);assert x.shape==(73,)
 a,ra=m.direct(x);b,rb=m.predict_ridge(x,W)
 out.append({'id':s['id'],'A':{'coeff':a.tolist(),**ra},'B':{'coeff':b.tolist(),**rb}})
 print(s['id'],ra['native_paired_view_calls'],flush=True)
write(D/'held-candidates.json',{'scope':'Frozen direct source-native control predictions, no truth/clip/time read.','held_measurement_sha256':H(D/'held-measurements.json'),'pure_calibration_sha256':H(D/'calibration-freeze.json'),'rows':out})
