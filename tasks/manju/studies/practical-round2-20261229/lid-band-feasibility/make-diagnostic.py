"""Generate read-only diagnostic from exact frozen constraint construction, no output model."""
from pathlib import Path
import hashlib
p=Path(__file__).parent/'build.py';s=p.read_text()
assert hashlib.sha256(p.read_bytes()).hexdigest()==[x.split()[0]for x in (p.parent/'prereg.sha256').read_text().splitlines()if x.split()[-1]=='build.py'][0]
prefix=s[:s.index(' final=b-mat@z')] if False else s[:s.index(' fun=lambda z:')]
# Keep exact source geometry and linear constraint construction; only row annotations.
prefix=prefix.replace("for side in ('R','L'):","for side in ('R',):")
prefix=prefix.replace('types=[];nopts=[];fixed_bad=[]','types=[];nopts=[];fixed_bad=[];meta=[];current={}')
prefix=prefix.replace('types.append(kind)','types.append(kind);meta.append(dict(current,kind=kind))')
prefix=prefix.replace("add(f,t*dxz/oldA[ix],.1-base,'orientation')","current={'weight':t,'native_head_face':int(face_ids[ix])};add(f,t*dxz/oldA[ix],.1-base,'orientation')")
prefix=prefix.replace('  for f in FF:\n   a=p[f];ab=a[:,:2];cand=', '  for ix,f in enumerate(FF):\n   a=p[f];ab=a[:,:2];cand=')
prefix=prefix.replace("add(f,b,target,'depth')","current={'weight':t,'native_head_face':int(face_ids[ix]),'native_optic_front_face':int(k)};add(f,b,target,'depth')")
assert 'meta.append' in prefix and 'for ix,f in enumerate(FF)' in prefix and prefix.count("native_head_face")==2
# No numerical model solve/shape export from build.py is retained: diagnostic only below.
suffix='''
 from scipy.optimize import linprog
 from scipy.sparse import hstack,csr_matrix
 assert len(meta)==len(b)==mat.shape[0]
 z0=np.clip(np.linalg.solve(K,rhs),-6,6);init=b-mat@z0
 failure=json.loads((D/'infeasible.json').read_text())
 initial={k:float(init[types==k].max())for k in ('depth','orientation')}
 assert initial==failure['initial'] and len(b)==failure['actual_constraint_rows']
 def witness(idx,lam=None,violation=None):
  a=mat.getrow(idx);d=dict(meta[idx],constraint_index=int(idx),rhs=float(b[idx]),coefficient_L1=float(np.abs(a.data).sum()),box_individual_upper=float(6*np.abs(a.data).sum()))
  if lam is not None:d['dual_lambda']=float(lam)
  if violation is not None:d['residual']=float(violation)
  return d
 ceiling=6*np.asarray(abs(mat).sum(1)).ravel()
 imposs=b-ceiling
 impossible=np.flatnonzero(imposs>.002)
 lp={}
 for kind in ('all','orientation','depth'):
  ii=np.arange(len(b))if kind=='all'else np.flatnonzero(types==kind)
  M=mat[ii];B=b[ii];N=len(ii)
  # Minimize a single uniform violation slack, no model variables emitted.
  constraint=hstack((-M,-csr_matrix(np.ones((N,1)))),format='csr')
  obj=np.r_[np.zeros(nf),1.]
  r=linprog(obj,A_ub=constraint,b_ub=-B,bounds=[(-6,6)]*nf+[(0,None)],method='highs')
  assert r.success
  z=r.x[:-1];slack=float(r.x[-1]);actual=B-M@z
  lam=-r.ineqlin.marginals;dual=float(lam@B-6*np.linalg.norm(M.T@lam,ord=1));ss=float(lam.sum())
  top=np.argsort(lam)[::-1];top=[k for k in top if lam[k]>1e-8][:12]
  worst=np.argsort(actual)[::-1][:8]
  lp[kind]={'rows':N,'minimum_uniform_slack':slack,'actual_max_residual':float(actual.max()),'feasible_under_frozen_.002_tolerance':bool(slack<=.002+1e-8),'dual_box_lower_bound':dual,'dual_weight_sum':ss,'dual_lower_bound_minus_optimum':dual-slack,'top_dual_conflict_rows':[witness(int(ii[k]),lam[k],actual[k])for k in top], 'worst_rows':[witness(int(ii[k]),None,actual[k])for k in worst]}
  # No optimizer z or geometry saved.
 out={'scope':'Read-only mathematical feasibility of exact same frozen R A,b and box; no candidate or fit exported; L original never attempted. LP active variable vector not retained. Mixed depth(mm)/normalized orientation rows use common frozen numerical tolerance .002; separate LPs also reported.','same_frozen_build_source_sha256':sha(D/'build.py'),'matrix_shape':mat.shape,'matrix_nnz':mat.nnz,'matrix_csr_SHA256':hashlib.sha256(mat.indptr.tobytes()+mat.indices.tobytes()+mat.data.tobytes()).hexdigest(),'rhs_SHA256':hashlib.sha256(b.tobytes()).hexdigest(),'original_prefit_max_violation_exact':initial,'individual_impossible_under_box_rows':len(impossible),'strongest_individual_box_witnesses':[witness(int(i),None,imposs[i])for i in np.argsort(imposs)[::-1][:10]if imposs[i]>.002],'lp':lp}
 (D/'feasibility-diagnostic.json').write_text(json.dumps(out,indent=2)+'\\n');print(json.dumps(out,indent=2))
 '''
(p.parent/'diagnose-feasibility.py').write_text(prefix+suffix)
