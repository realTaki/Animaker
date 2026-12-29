"""Matched actual neutral+scalar observations only; one A/B per genuine qualifying endpoint."""
from tip_dorsal import *
from scipy.optimize import least_squares
import subprocess
subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=S,check=True)
st=time.monotonic();q=json.loads((S/'tip-neutral-qualification.json').read_text());o=json.loads((S/'observations/acquisition.json').read_text())
g=load(raw(),False);assert not g['truth']and attrs(g)==o['actualOriginalNativeAttrs'];P,F=g['P'],g['T'];L,C,O=domains(g);n,roster=from_neutral(q);pp=continuous(P,F[O],roster);assert pp is not None and np.max(abs(pp-n))<=2*PX and np.array_equal(n,np.asarray(o['actualNeutralObservedValuesM']))
M=dorsal_design(g,roster);bounds=coef_bounds(g);fd=S/'frozen';fd.mkdir(exist_ok=False);out={}
class Cap(Exception):pass
for k in o['actualEligibleKeys']:
 target=np.asarray(o['actualTargets'][k]['actualObservedValuesM']);out[k]={}
 for a,j in [('A',3),('B',4)]:
  t0=time.monotonic();trace=[];best=[float('inf'),None];cap=240
  def res(c):
   if len(trace)>=cap:raise Cap()
   p=apply(g,M,c*bounds[:j]);z=continuous(p,F[O],roster);err=np.full(18,20.)if z is None else (z-pp+n-target)*1000;v=np.r_[err,.05*c];cost=float(v@v);trace.append([len(trace)+1,*c.tolist(),cost])
   if cost<best[0]:best[:]=cost,np.asarray(c).copy()
   return v
  try:
   z=least_squares(res,np.zeros(j),bounds=(-np.ones(j),np.ones(j)),method='trf',ftol=1e-6,gtol=1e-6,xtol=1e-6,max_nfev=240)
   c=z.x;success=bool(z.success);msg=str(z.message);rank=int(np.linalg.matrix_rank(z.jac));sing=np.linalg.svd(z.jac,compute_uv=False).tolist();obs_sing=np.linalg.svd(z.jac[:18],compute_uv=False).tolist();obs_rank=int(np.linalg.matrix_rank(z.jac[:18]))
  except Cap:
   c=best[1];success=False;msg='Exact forward residual call cap';rank=None;sing=None;obs_sing=None;obs_rank=None
  assert c is not None and len(trace)<=cap
  v=apply(g,M,c*bounds[:j]);assert np.isfinite(v).all() and np.array_equal(v[~L],P[~L])
  p=fd/f'{k}-{a}-positions.npy';np.save(p,v);t=fd/f'{k}-{a}-trace.json';wr(t,trace)
  z=continuous(v,F[O],roster);err=None if z is None else(z-pp+n-target)*1000
  r={'params':(c*bounds[:j]).tolist(),'parameterCount':j,'solverSuccess':success,'solverMessage':msg,'solverCalls':len(trace),'observationOnlyJacobianRank':obs_rank,'observationOnlySingularValues':obs_sing,'observedJacobianRankWithRegularization':rank,'observedJacobianSingularValuesWithRegularization':sing,'actualParameterBounds':bounds[:j].tolist(),'boundSaturated':(abs(c)>.999).tolist(),'withinBounds':bool(np.all(abs(c)<=1+1e-10)),'continuousTrainMAEMM':None if err is None else float(np.mean(abs(err))),'actualMaxNativeDisplacementMM':float(np.linalg.norm(v-P,axis=1).max()*1000),'positionSHA':ah(v),'positionFileSHA':hf(p),'traceSHA':hf(t),'elapsedS':time.monotonic()-t0}
  out[k][a]=r;print(k,a,r,flush=True)
wr(fd/'freeze.json',{'protocolSHA':hf(S/'protocol.md'),'sourceAcquisitionSHA':hf(S/'observations/acquisition.json'),'actualSourceNativeAttrs':attrs(g),'actualNeutralFieldNeverRequestedTargetValues':True,'eligibleTargets':o['actualEligibleKeys'],'sourceNeutralBiasMM':((pp-n)*1000).tolist(),'actualDorsalDesignSHA':ah(M),'sourceTargetTruthNeverOpenedByFit':True,'arms':out,'elapsedS':time.monotonic()-st,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
