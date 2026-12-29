"""Actual source-only fixed development phase observations; no phase mapping, blend or held starts."""
from pathlib import Path
import sys,numpy as np,json,time,hashlib
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');z=np.load(D/'private-sole-domain-corrected.npz');first=z['first'];ix=z['ix']
phase=np.arange(64,dtype=float)/64
out={};rows={};tic=time.monotonic()
for c in ['Walk_Loop','Run_Loop']:
 T=m.clip_length(c);x=[]
 for p in phase:
  q=m.parts(only=['Legs/0'],clip=c,time=float(p*T))[0].points;assert np.max(np.linalg.norm(q-q[first[ix]],axis=1))*1000<1e-6;x.append(np.stack([q[first[z[s+'_sole_weld_ids']]]for s in 'lr']))
 x=np.asarray(x);out[c]=x;mm=x*1000;row={'native_duration_s':T,'source_dev_phases':phase.tolist(),'feet':{}}
 for i,s in enumerate('lr'):
  y=mm[:,i,:,1];r={'actual_lower_envelope_minY_mm':y.min(1).tolist(),'actual_lower_envelope_p05Y_mm':np.quantile(y,.05,axis=1).tolist(),'source_sole_minY_range_mm':[float(y.min()),float(y.max())],'source_p05Y_range_mm':[float(np.quantile(y,.05,axis=1).min()),float(np.quantile(y,.05,axis=1).max())]};row['feet'][s]=r
  print(c,s,'minY range',round(float(y.min()),3),round(float(y.min(1).max()),3),'p05 range',r['source_p05Y_range_mm'],flush=True)
 rows[c]=row
np.savez_compressed(D/'private-source-dev-soles-corrected.npz',phases=phase,**out)
rec={'scope':'Fixed64 actual known native source development phase samples each original authored locomotion loop, actual selected original true physical material sole vertices world coordinates. No source holdout times or candidates.','rows':rows,'source_dev_pose_count':128,'private_actual_dev_soles_SHA256':hashlib.sha256((D/'private-source-dev-soles-corrected.npz').read_bytes()).hexdigest(),'elapsed_s':time.monotonic()-tic}
(D/'source-cycle-dev-corrected.json').write_text(json.dumps(rec,indent=2)+'\n')
