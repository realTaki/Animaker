"""Run two fixed endpoint arms, no author garment targets in fit input."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from geometry import bind_rest,transfer,independent_shape,boundary
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=D/'private/fit-input.npz';a=np.load(p);assert 'garment_keys' not in a.files
 P,F,K=a['body_P'],a['body_F'],a['body_keys'];G,GF=a['garment_P'],a['garment_F'];t=time.perf_counter()
 i,b,o,d=bind_rest(P,F,G);B0=transfer(P,F,i,b,o);binding_time=time.perf_counter()-t
 assert np.max(np.abs(B0-G))<1e-9;assert np.min(o[:,2])>0
 out={};timeB=[];timeA=[];R=[];fixed,_=boundary(GF)
 for k in range(2):
  p1=P+K[k];t=time.perf_counter();b1=transfer(p1,F,i,b,o);timeB.append(time.perf_counter()-t)
  t=time.perf_counter();a1,log=independent_shape(p1,F,G,GF,b1,o[:,2],d,steps=6);timeA.append(time.perf_counter()-t)
  assert np.array_equal(a1[fixed],b1[fixed])
  for nm,x in [('A',a1),('B',b1)]:out.setdefault(nm,[]).append(x-G)
  R.append({'index':k,'fit_log_A':log,'B_endpoint_elapsed_s':timeB[-1],'A_refit_elapsed_s':timeA[-1]})
 for nm,v in out.items():np.savez_compressed(D/f'private/{nm}-keys.npz',keys=np.array(v))
 q={'fit_input_sha256':sha(D/'private/fit-input.npz'),'A_keys_sha256':sha(D/'private/A-keys.npz'),'B_keys_sha256':sha(D/'private/B-keys.npz'),'binding_time_s':binding_time,'B_total_elapsed_s':binding_time+sum(timeB),'A_total_elapsed_s':binding_time+sum(timeB)+sum(timeA),'A_refit_s':sum(timeA),'actual_binding_gap_mm_percentiles':np.percentile(o[:,2]*1000,[0,5,50,95,100]).tolist(),'rest_binding_reconstruction_max_m':float(np.max(np.abs(B0-G))),'exact_common_boundaries':len(fixed),'manual_shape_specific_adjustments':0,'states':R}
 (D/'fit-receipt.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(q,indent=2))
if __name__=='__main__':main()
