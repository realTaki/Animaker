"""Isolated A/B fits: only the 21 source-observed depths and oracle XY/I."""
import json,time
import numpy as np
from pathlib import Path
from common import sha,emit,design
from glb import export_glb
assert json.loads(Path('source-qualification.json').read_text())['qualified']
assert not Path('candidates').exists()
t0=time.perf_counter(); Path('candidates').mkdir()
with np.load('source-observation-private.npz',allow_pickle=False) as z:
    q=z['train_xy'];d=z['train_z'];xy=z['chart_xy'];f=z['chart_F'];v=z['source_vertex_ids'];ids=z['source_face_ids']
assert len(q)==21 and len(d)==21 and len(xy)==36 and len(f)==49
res={}
for a in 'AB':
    t=time.perf_counter()
    D=design(q,a); c=np.linalg.lstsq(D,d,rcond=None)[0]
    assert np.linalg.matrix_rank(D)==9
    rr=D@c-d
    p=np.c_[xy,design(xy,a)@c]
    np.savez_compressed('candidates/'+a+'.npz',coefficients=c,P=p,F=f,source_vertex_ids=v,source_face_ids=ids,train_residual_mm=rr)
    export_glb('candidates/'+a+'.glb',p,f)
    res[a]={'train_rms_mm':float(np.sqrt(np.mean(rr*rr))),'train_max_mm':float(np.max(abs(rr))),'time_s':time.perf_counter()-t,'candidate_sha':sha('candidates/'+a+'.npz'),'glb_sha':sha('candidates/'+a+'.glb')}
emit('fit-receipt.json',{'fit_input_sha':sha('source-observation-private.npz'),'fit_only_21_true_first_hit_depths':'known oracle chart xy/I (no native z, held rays or full source read by fitter)','num_fit_per_arm':1,'same9_terms_count':True,'results':res,'wall_s':time.perf_counter()-t0})
print(json.dumps(res,indent=2))
