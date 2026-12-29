"""Only source-observed A/B 21-depth sets; identical fixed 9-coeff basis."""
from source import design,sha,emit,export_glb
import numpy as np,time,json
from pathlib import Path
assert json.loads(Path('source-qualification.json').read_text())['qualified']
assert not Path('candidates').exists()
t0=time.perf_counter();Path('candidates').mkdir()
res={}
with np.load('observations-private.npz',allow_pickle=False) as z:
    xy=z['chart_xy'];f=z['chart_F'];vi=z['source_vertex_ids'];fi=z['source_face_ids']
    assert len(xy)==36 and len(f)==46
    for a in 'AB':
        t=time.perf_counter();q=z[a+'_q'];d=z[a+'_z'];assert len(q)==21 and len(d)==21
        D=design(q);c=np.linalg.lstsq(D,d,rcond=None)[0]; assert np.linalg.matrix_rank(D)==9
        rr=D@c-d;p=np.c_[xy,design(xy)@c]
        np.savez_compressed('candidates/'+a+'.npz',coefficients=c,P=p,F=f,source_vertex_ids=vi,source_face_ids=fi,train_residual_mm=rr)
        export_glb('candidates/'+a+'.glb',p,f)
        res[a]={'train_rms_mm':float(np.sqrt(np.mean(rr**2))),'train_max_mm':float(abs(rr).max()),'time_s':time.perf_counter()-t,'candidate_sha':sha('candidates/'+a+'.npz'),'glb_sha':sha('candidates/'+a+'.glb')}
emit('fit-receipt.json',{'fit_input_sha':sha('observations-private.npz'),'same9_basis':True,'same21_observation_count':True,'num_fit_per_arm':1,'results':res,'wall_s':time.perf_counter()-t0})
print(json.dumps(res,indent=2))
