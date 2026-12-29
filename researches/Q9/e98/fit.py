"""Matched source-observation estimation; no actual target field request or held data."""
from model import *
from scipy.optimize import minimize
import subprocess,time,resource
D=Path(__file__).resolve().parent
subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
s0=time.monotonic();q=json.loads((D/'neutral-qualification.json').read_text());o=json.loads((D/'observations/acquisition.json').read_text());assert o['actualSourceQualifies'] and o['neutralQualificationSHA']==hf(D/'neutral-qualification.json')
g=load(raw(),False);assert not g['truth'] and attrs(g)==q['actualOriginalNativeAttrs'];P=g['P'];loc,core,ob=domains(g)
A,B,owner,gs=fields(g);assert ah(A)==q['actualProfileSupport']['AfieldSHA']and ah(B)==q['actualProfileSupport']['BfieldSHA']
section=x_sections(g,o['actualTargetObservation']['actualRows']);p0=predict(P,section);r0=np.asarray(q['actualNeutralMeasured']['actualObservedValuesM']);target=np.asarray(o['actualTargetObservation']['actualObservedValuesM']);scale=COEFF_HI.copy()
assert np.array_equal(p0,np.asarray(q['actualNeutralContinuous']))
fd=D/'frozen';fd.mkdir(exist_ok=False);arms={}
for arm,field in [('A',A),('B',B)]:
 t0=time.monotonic();seq=[]
 def pos(c):
  v=P.copy();v[:,1]+=field*(c[0]*.001+c[1]*(P[:,1]-CENTER[1]));v[:,2]+=field*(c[2]*.001+c[3]*(P[:,2]-CENTER[2]));return v
 def fun(c):
  err=(predict(pos(c),section)-p0+r0-target)*1000;den=float(np.mean(err*err)+.02*np.mean((c/scale)**2));seq.append([len(seq)+1,*np.asarray(c).tolist(),den]);return den
 res=minimize(fun,np.zeros(4),method='Powell',bounds=list(zip(COEFF_LO,COEFF_HI)),options={'maxfev':200,'xtol':1e-4,'ftol':1e-7})
 v=pos(res.x);assert len(seq)==res.nfev<=200 and np.isfinite(v).all() and np.array_equal(v[:,0],P[:,0])and np.array_equal(v[~loc],P[~loc])
 assert np.array_equal(v,position(g,arm,res.x))
 path=fd/f'{arm}-positions.npy';np.save(path,v)
 err=(predict(v,section)-p0+r0-target)*1000
 rec={'actualParameters':res.x.tolist(),'actualObjectiveCalls':int(res.nfev),'actualConverged':bool(res.success),'actualSolverMessage':str(res.message),'actualObjective':float(res.fun),'actualBoundSaturated':(np.abs(np.abs(res.x)-COEFF_HI)<1e-3).tolist(),'actualParameterWithinBounds':bool(np.all(res.x>=COEFF_LO)&np.all(res.x<=COEFF_HI)),'actualContinuousSupportErrorMM':err.tolist(),'actualContinuousSupportMAEMM':float(np.mean(abs(err))),'actualMaxNativeDisplacementMM':float(np.linalg.norm(v-P,axis=1).max()*1000),'actualNativePositionArraySHA':ah(v),'actualNativePositionFileSHA':hf(path),'actualExactX':True,'actualExactOutside':True,'elapsedS':time.monotonic()-t0}
 wr(fd/f'{arm}-objective-trace.json',seq);rec['actualTraceSHA']=hf(fd/f'{arm}-objective-trace.json');arms[arm]=rec;print(arm,rec,flush=True)
wr(fd/'freeze.json',{'protocolSHA':hf(D/'protocol.md'),'actualSourceAcquisitionSHA':hf(D/'observations/acquisition.json'),'neutralQualificationSHA':hf(D/'neutral-qualification.json'),'actualOriginalNativeAttrs':attrs(g),'actualTargetFieldNeverRequestedByFit':True,'actualTargetTruthHashNeverOpenedByFit':True,'arms':arms,'elapsedS':time.monotonic()-s0,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
