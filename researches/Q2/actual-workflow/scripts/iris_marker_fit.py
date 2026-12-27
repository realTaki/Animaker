"""One predeclared oracle-visible-2D internal feature ablation.
Same 5 primary cameras, 11 untouched held, same candidate topology and
plane3/cap4 parameter basis. No source XYZ/depth in fitting.
"""
from pathlib import Path
import json,hashlib
import numpy as np
# Pure 2D source-mask loader, mesh-row projections, feature basis from prior
# experiment. Prefix stops before actual fit or source geometry/held load.
s=Path(__file__).with_name('iris_support_fit.py').read_text()
exec(s.split('models={};reports={};meshes={}')[0],globals())
oldp=D/'iris-support-prefit.json';old=json.loads(oldp.read_text())
assert sha(oldp)=='b4073c469ce4e906bf70f67b197eb50c699b87b5ca787d40eb9f6493850415da'
mp=R/'oracle_markers_training_only/observations.json';m=json.loads(mp.read_text())
assert sha(mp)=='a1d315408bf564b325027ee477f03305a718c5f3b284b77e16d874b14c55bb1d'
assert m['sourceIsolationReceiptSHA']==sha(rp)
# Fit process consumes only 2D marker centers and IDs. No held marker
# rendering or true source point coordinates exist in this file.
def marker_rows(p,t,W,label):
 obs=m['instances'][label]['markers'];out=[]
 for o in obs:
  ref=np.array(o['source2DPixelCenter'])-320
  membership=[]
  for i,f in enumerate(t):
   a,b,c=p[f];q=ref-a;u=b-a;v=c-a;den=u[0]*v[1]-u[1]*v[0]
   x=(q[0]*v[1]-q[1]*v[0])/den;y=(u[0]*q[1]-u[1]*q[0])/den
   if x>=-1e-8 and y>=-1e-8 and x+y<=1+1e-8:membership.append((i,np.array([1-x-y,x,y])))
  if not membership:continue
  i,ww=membership[0];w=ww@W[t[i]]
  for a in E:
   target=o['observations'][str(a)]
   if target is None:continue
   if abs(target[1]-(ref[1]+320))>1.:raise ValueError('marker epipolar y inconsistent')
   out.append(dict(id=int(o['id']),yaw=a,src=ref,target=np.array(target)-320,tri=i,bary=ww,W=w))
 return out
def marker_visible(p,t,z,q):
 a=np.deg2rad(q['yaw']);ca=np.cos(a);sa=np.sin(a);P=np.c_[p,z]
 n=np.cross(P[t[:,1]]-P[t[:,0]],P[t[:,2]]-P[t[:,0]]);d=np.array([sa,0,ca]);front=n@d>1e-10
 j=q['tri']
 if not front[j]:return False
 px=np.c_[p[:,0]*ca-z*sa,p[:,1]];depth=p[:,0]*sa+z*ca
 xy=q['bary']@px[t[j]];z0=q['bary']@depth[t[j]]
 tt=t[front];A=px[tt[:,0]];u=px[tt[:,1]]-A;v=px[tt[:,2]]-A;det=u[:,0]*v[:,1]-u[:,1]*v[:,0];w=xy-A
 # True self-visibility of the candidate's actual marker triangle.
 x=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/det;y=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/det
 inside=(x>=-1e-7)&(y>=-1e-7)&(x+y<=1+1e-7)
 zz=depth[tt[:,0]]+x*(depth[tt[:,1]]-depth[tt[:,0]])+y*(depth[tt[:,2]]-depth[tt[:,0]])
 return bool(z0>=np.max(zz[inside],initial=-np.inf)-.2)
def solve_marker(p,t,front,obs,c,r,cap,initial,label):
 W=xy_basis(p,c,r,cap);K=W.shape[1]
 rows,summary=curve_rows(front,obs,p,t,c,r,cap);count=Counter(q['y']for q in rows)
 mass=np.array([1/count[q['y']]for q in rows]);sqrtw=np.sqrt(mass)
 M=marker_rows(p,t,W,label);mc=Counter(q['id']for q in M)
 # Predeclared balanced group mass: each ID shares its weight across
 # correlated cameras; marker group mass equals both edge coordinates'
 # total group mass. This adds information, not more shape controls.
 if len(mc)<5 or len(set(q['yaw']for q in M))<2:return None,{'rejected':'too few actual visible 2D marker IDs'}
 markTotal=2*len(count);markw=np.sqrt(np.array([markTotal/(len(mc)*mc[q['id']])for q in M]))
 reg=np.array([.03,.05,.05]+([.15]if cap else []));bounds=np.r_[240.,60.,60.,float(min(r))]if cap else np.array([240.,60.,60.])
 def measure(d,report=False):
  errs=[];pen=[];bad=0
  for q in rows:
   a=np.deg2rad(q['yaw']);ca=np.cos(a);sa=np.sin(a)
   x0=ca*q['x0']-sa*(zprior+q['B0']@d);x1=ca*q['x1']-sa*(zprior+q['B1']@d);delta=x1-x0;visible=delta>1e-9
   if visible.any():lo=float(x0[visible].min());hi=float(x1[visible].max());p0=0.
   else:
    lo=hi=float((np.min(np.r_[x0,x1])+np.max(np.r_[x0,x1]))/2);p0=float(max(0.,.05-np.max(delta)));bad+=1
   errs.extend([lo-q['lo'],hi-q['hi']]);pen.append(p0)
  me=[]
  for q in M:
   a=np.deg2rad(q['yaw']);pred=q['src'][0]*np.cos(a)-(zprior+q['W']@d)*np.sin(a);me.append(pred-q['target'][0])
  e=np.array(errs);v=np.array(pen);mi=np.array(me)
  if report:
   z=zprior+W@d;badM=sum(not marker_visible(p,t,z,q)for q in M)
   return dict(targetRowPairs=len(rows),sourceUniqueRows=len(count),noFrontFacingPredictions=bad,unweightedBoundaryMAEPx=float(np.mean(abs(e))),markerRows=len(M),markerIDs=len(mc),markerMAEPx=float(np.mean(abs(mi))),markerCandidatePhysicallyHidden=badM)
  return np.r_[e*np.repeat(sqrtw,2),v*sqrtw,mi*markw,reg*d]
 starts=[np.r_[initial,0.]if cap else initial.copy()]
 if cap:
  for h in [-.25*min(r),.25*min(r)]:starts.append(np.r_[initial,h])
 results=[]
 for d in starts:
  sol=least_squares(measure,d,bounds=(-bounds,bounds),loss='soft_l1',f_scale=2.,max_nfev=160,x_scale='jac')
  if sol.success and np.isfinite(sol.x).all():results.append(sol)
 if not results:return None,{'rejected':'no converged model'}
 best=min(results,key=lambda x:x.cost)
 A=best.jac[:-K];sv=np.linalg.svd(A,compute_uv=False);rank=int(np.linalg.matrix_rank(A));cond=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
 info=dict(parameters=K,actualTrainingViewRows=summary,rank=rank,approximateRobustObservationJacobianCondition=cond,trainCost=float(best.cost),candidateStarts=len(results),coefficientsPx=best.x.tolist(),markerWeightMass=float((markw**2).sum()),contourEndpointWeightMass=float(2*mass.sum()),**measure(best.x,True))
 if rank<K or cond is None or cond>1000 or info['noFrontFacingPredictions']>.1*len(rows)or info['markerCandidatePhysicallyHidden']>.1*len(M):
  info['rejected']='insufficient actual forward visibility or observability; diagnostic only'
 return zprior+W@best.x,info
models={};reports={};meshes={}
for i,k in enumerate(names):
 front=O[k][0];q=old['candidates']['flat'][i];p=np.array(q['frontXY']);t=np.array(q['faces']);meshes[i]=(p,t)
 v=old['reports'][str(i)];center=np.array(v['centerPx']);radii=np.array(v['radiiPx']);initial=np.array(v['planeInitOnly45']['coefficientsPx'])
 reports[i]={'sourceObservationLabel':k,'sameActualPriorXYI':True,'centerPx':center.tolist(),'radiiPx':radii.tolist()};models[i]={}
 for name,cap in [('marker-plane',False),('marker-ellipsoid-cap',True)]:
  z,info=solve_marker(p,t,front,O[k],center,radii,cap,initial,k);reports[i][name]=info
  if z is not None:models[i][name]=z
 print(i,reports[i],flush=True)
freeze={'scope':'Single predeclared oracle internal visible 2D marker correspondence ablation; no GT point positions or depth/triangle IDs in fit process. Same original candidate front XY/P/I, camera roster, plane3/cap4 and signed cap family bounds, contour objective/robust scale/starts. Marker group total weight equals contour endpoint group total, fixed not tuned on held. Rejected training models still retained diagnostic, not promotion.','priorIrisFreezeSHA':sha(oldp),'markerObservationSHA':sha(mp),'preregisteredSuccess':{'heldCommonDepthMAEAtLeastHalfPrior2DCap':True,'strictOtherOriginalFacePairsMustStayZero':True,'rearVisibleCoverageReportedSeparately':True},'fits':reports,
 'candidates':{name:[dict(frontXY=meshes[i][0].tolist(),faces=meshes[i][1].tolist(),z=models[i][name].tolist())for i in [0,1]]for name in ['marker-plane','marker-ellipsoid-cap']if all(name in models[i]for i in [0,1])}}
fp=D/'iris-marker-prefit.json';fp.write_text(json.dumps(freeze,indent=2,allow_nan=False));frozenSHA=sha(fp);print('FROZEN',frozenSHA,flush=True)
# Reuse exact earlier held evaluation only after all marker candidates frozen.
# The prior evaluation scorer reads full true source and held here, not in fit.
tail=s.split('# Actual held source geometry only after freeze.')[1]
a=tail.index('# The rejected plane coefficients');b=tail.index('results={}',a)
tail=tail[:a]+"diagnostic=dict(freeze['candidates'])\n"+tail[b:]
tail=tail.replace("D/'private-iris-support-results.json'","D/'private-iris-marker-results.json'")
tail=tail.replace("'training reject, diagnostic only'if model.endswith('-rejected')else 'frozen study candidate'","'training reject, diagnostic only'if any('rejected' in reports[i][model]for i in [0,1])else 'frozen study candidate'")
exec(tail,globals())
