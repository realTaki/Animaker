"""One frozen common rest envelope and two original body cages; training only."""
import argparse,json,time
from pathlib import Path
import numpy as np
from common import C,sha,dump,ROOT
from design import read_train,ray_profiles,build,shared_weight_parameters,apply_weights
def main():
 p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);a=p.parse_args()
 assert not a.fit.exists();a.fit.mkdir();t=time.monotonic()
 rig,A,masks=read_train(a.train);prof,diag=ray_profiles(A,masks)
 dump(a.fit/'support.json',diag)
 if len(prof)!=5:
  dump(a.fit/'feasibility-fail.json',{'status':'abstain_insufficient_actual_observed_support','details':diag,'elapsed_s':time.monotonic()-t});print('STOP support',diag,flush=True);return
 try:
  models,expected,rad,commonCount,ids,centers=build(A,prof)
 except (ValueError,AssertionError) as e:
  dump(a.fit/'feasibility-fail.json',{'status':'connected_or_budget_structural_feasibility_failed','error':repr(e),'elapsed_s':time.monotonic()-t});print('STOP topology',repr(e),flush=True);return
 dump(a.fit/'common-profile-private.json',{k:{'stationCentersMm':P.tolist(),'stationTangents':D.tolist(),'observedRadialProfilesMm':R.tolist()}for k,(P,D,R) in prof.items()})
 w=shared_weight_parameters(A,prof);dump(a.fit/'common-weight-private.json',w)
 # Source-derived train controls only, no donor source arrays.
 report={'common_control_count':int(sum(len(p) for p,t,r in prof.values())),'profile_support_sha256':sha(a.fit/'support.json'),'common_protected_vertices':commonCount,'shared_weight_rule':w['weight_rule'],'external_boundary_ring_counts':[len(x)for x in expected],'elapsed_s':0,'arms':{}}
 for k,(P,F,pr,before,after) in models.items():
  J,W=apply_weights(P,w)
  path=a.fit/f'{k}-original.npz';np.savez(path,P=P.astype(np.float32),F=F,J=J,W=W,protected=pr,external=np.concatenate(expected).astype(np.float32))
  report['arms'][k]={'before_budget':before,'physical':after,'candidate_private_array_sha256':sha(path),'weight_sum_max_error':float(np.max(abs(W.sum(1)-1))),'protected_faces':int(pr.sum())}
 X=np.load(a.fit/'A-original.npz');Y=np.load(a.fit/'B-original.npz')
 for k in ['P','J','W']:assert np.array_equal(X[k][X['F'][X['protected']]],Y[k][Y['F'][Y['protected']]])
 assert np.array_equal(X['external'],Y['external'])
 for ring in X['external']:
  ix=np.flatnonzero(np.all(X['P']==ring,axis=1));iy=np.flatnonzero(np.all(Y['P']==ring,axis=1));assert len(ix)==len(iy)==1 and np.array_equal(X['J'][ix],Y['J'][iy]) and np.array_equal(X['W'][ix],Y['W'][iy])
 report['elapsed_s']=time.monotonic()-t;dump(a.fit/'fit-report.json',report)
 files={p.name:sha(p)for p in a.fit.iterdir() if p.is_file()};dump(a.fit/'rest-freeze.json',{'files':files,'training_manifest_sha256':sha(a.train/'manifest.json'),'prereg_code_sha256':sha(ROOT/'code.sha256')})
 print('actual shared original candidates frozen',sha(a.fit/'rest-freeze.json'),report,flush=True)
if __name__=='__main__':main()
