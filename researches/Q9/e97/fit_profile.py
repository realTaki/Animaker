"""Standalone source-observation-only bounded four/six parameter fits. No native source access."""
from pathlib import Path
import numpy as np,json,hashlib,time,argparse
from scipy.optimize import minimize
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--config',required=True);p.add_argument('--joints',required=True);p.add_argument('--output',required=True);a=p.parse_args();f=Path(a.input);O=Path(a.output);H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert H(f)==a.expected_sha
z=np.load(f);cfg=json.loads(Path(a.config).read_text());j=json.loads(Path(a.joints).read_text());O.mkdir(exist_ok=False)
Y=z['profileY'];support=z['observedSupportMinMax'];rights=z['cameraRightXZ'];knee=z['nativeKnee'];ankle=z['nativeAnkle'];Agrid=np.arange(cfg['fitAngleSamples'])*2*np.pi/cfg['fitAngleSamples'];Cgrid=np.arange(cfg['convexCheckSamples'])*2*np.pi/cfg['convexCheckSamples']
assert support.shape==(9,4,2)and rights.shape==(4,2)and np.isfinite(support).all()
def poly(par,k,bone,angle):
 dx,rx,rf,rb=par;s=np.sin(angle);f=np.cos(angle);g=1+np.where(f>0,k[0],k[1])*np.sin(2*angle)**2
 return np.stack([bone[0]+dx+s*rx*g,bone[2]+f*np.where(f>0,rf,rb)*g],axis=-1)
def turns(x):
 u=np.roll(x,-1,axis=0)-x;v=np.roll(u,-1,axis=0);n=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1);assert np.min(n)>1e-15
 return (u[:,0]*v[:,1]-u[:,1]*v[:,0])/n
def solve(y,s,arm):
 bone=ankle+(knee-ankle)*(y-ankle[1])/(knee[1]-ankle[1]);cx=s[0].mean();rx=(s[0,1]-s[0,0])/2;zlo=-s[1,1];zhi=-s[1,0];p0=np.array([cx-bone[0],rx,zhi-bone[2],bone[2]-zlo]);assert min(p0[1:])>0
 bounds=[(-1,1)]+[(cfg['radiusFractionBounds'][0]-1,cfg['radiusFractionBounds'][1]-1)]*3
 if arm=='B':bounds +=[(-1,1)]*2
 mult=np.r_[cfg['maxCenterShiftM'],p0[1:]]
 calls=[0,0]
 def unpack(q):
  pp=p0+np.asarray(q[:4])*mult;k=np.zeros(2)if arm=='A'else np.asarray(q[4:])*cfg['maxKAbs'];return pp,k
 def residual(q):
  pp,k=unpack(q);x=poly(pp,k,bone,Agrid);v=x@rights.T;pred=np.stack([v.min(0),v.max(0)],axis=1);err=(pred-s)*1000
  return err,pred,pp,k
 def obj(q):
  calls[0]+=1
  if calls[0]>cfg['maxObjectiveCalls']:raise RuntimeError('fixed objective budget exceeded')
  e,_,pp,k=residual(q);return float(np.sum(e*e)+np.sum((cfg['basePriorPenalty']*(pp-p0)*1000)**2)+np.sum((cfg['nonellipticPriorPenaltyMm']*k)**2))
 def feasible(q):
  calls[1]+=1
  if calls[1]>cfg['maxConstraintCalls']:raise RuntimeError('fixed constraint budget exceeded')
  pp,k=unpack(q);return 1e-8-turns(poly(pp,k,bone,Cgrid))
 t=time.perf_counter();q=np.zeros(len(bounds));ans=minimize(obj,q,method='SLSQP',bounds=bounds,constraints=[{'type':'ineq','fun':feasible}],options={'maxiter':cfg['maxOptimizerIterations'],'ftol':1e-10,'disp':False})
 err,pred,pp,k=residual(ans.x);tv=turns(poly(pp,k,bone,Cgrid));ok=bool(ans.success and np.isfinite(ans.x).all()and np.min(pp[1:])>0 and np.max(tv)<=1e-7 and np.max(abs(k))<=cfg['maxKAbs']+1e-10)
 row={'yM':float(y),'profileRow':[float(y),float(pp[1]),float(pp[2]),float(pp[3]),float(pp[0])],'nonellipticRow':[float(y),*k.tolist()],'sourceObservationSupport':s.tolist(),'fittedSupport':pred.tolist(),'observedSupportRMSMm':float(np.sqrt(np.mean(err**2))),'observedSupportMaxMm':float(abs(err).max()),'maxSignedConsecutiveTurn':float(tv.max()),'actualSolverSuccess':bool(ans.success),'actualSolverStatus':int(ans.status),'actualSolverMessage':str(ans.message),'objectiveCalls':calls[0],'constraintCalls':calls[1],'iterations':int(ans.nit),'actualOptimizerWallSeconds':time.perf_counter()-t,'qualified':ok}
 return row
out={}
for arm in ('A','B'):
 rows=[solve(y,s,arm)for y,s in zip(Y,support)];out[arm]={'rows':rows,'qualified':all(x['qualified']for x in rows),'allSupportRMSMm':float(np.sqrt(np.mean([x['observedSupportRMSMm']**2 for x in rows]))),'allSupportMaxMm':max(x['observedSupportMaxMm']for x in rows)}
 print(arm,out[arm]['qualified'],out[arm]['allSupportRMSMm'],out[arm]['allSupportMaxMm'],[(x['actualSolverStatus'],x['iterations'])for x in rows],flush=True)
with (O/'profile-fit-receipt.json').open('x')as h:json.dump({'scope':'One source-observed profile fit per actual arm; no original radial source truth read.','actualInputSHA256':H(f),'arms':out},h,indent=2);h.write('\n')
assert all(x['qualified']for x in out.values()),'source-observation prospective profile solver/convexity guard STOP; no candidate'
request={'inputSHA256':H(f),'sourceKnownJoints':j['actualSourceJointWorldCoordinates'],'samples':np.stack([z['localObservedY'],z['localObservedAngle']],axis=1).tolist(),'bounds':[float(Y[0]),float(Y[-1])],'maxKAbs':cfg['maxKAbs'],'arms':{k:{'profile':[r['profileRow']for r in v['rows']],'nonelliptic':[r['nonellipticRow']for r in v['rows']]}for k,v in out.items()}}
with (O/'sample-request.json').open('x')as h:json.dump(request,h,separators=(',',':'));h.write('\n')
