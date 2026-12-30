"""Four-view actual observed intervals -> continuous numeric table, then matched-output topology selection.
No native source import, no held render or target interior arrays."""
from common import *
from scipy.optimize import least_squares
LOW=np.array([-180,-180,-180,-180,-6,.35,-.9,.35,-.9,-50.]);HIGH=np.array([180,180,180,180,6,2.8,1,2.8,1,50.])
SS=np.linspace(0.,1.,SAMPLES);FF=face_index(SAMPLES);EDGES=np.unique(np.sort(FF[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
DIR=np.c_[np.cos(np.radians(TRAIN)), -np.sin(np.radians(TRAIN))]
def unit(a):return a/np.linalg.norm(a)
def dat():
 j=rd(D/'observed-point-table.json');assert j['eligible'] and j['preregSHA256']==verify_lock()
 C=np.array(j['rootCenter']);L=np.array(j['rootFrameRows']);rootP=np.array(j['rootAnchorP'])
 v=[j['measuredPointTable'][i] for i in j['validCommonStationIndices']]
 return {'j':j,'C':C,'L':L,'rootP':rootP,'rootLocal':(rootP-C)@L.T*1000,'commonTravel':j['commonTravelMM'],'y':np.array([a['actualLongitudinalMM']for a in v]),'obs':np.array([a['perViewIntervalsMM']for a in v]).transpose(1,0,2),'tip':np.array(j['tipSupportMM'])}
def initialize(d):
 prior=rd(PRIOR/'candidate/fit.json');q=np.array(prior['status']['B']['shapeControls'],float);assert q.shape==(10,)
 # Both actual old/new gauges use the same root; preserve prior estimated travel as initialization only.
 oldTravel=float(np.load(PRIOR/'observations/1975-fit-input.npz',allow_pickle=False)['commonTravel'])*1000
 q=q.copy();q[4]+=oldTravel-d['commonTravel']
 return np.clip(q,LOW+1e-7,HIGH-1e-7)
def rows_local(d,x):
 s=SS;tr=d['commonTravel']+x[4];pw,fw,pd,fd,rdeg=x[5:]
 C=np.c_[x[0]*s*s+x[1]*s*s*s,tr*s,x[2]*s*s+x[3]*s*s*s]
 Cdot=np.c_[2*x[0]*s+3*x[1]*s*s,np.full(len(s),tr),2*x[2]*s+3*x[3]*s*s]
 W=(1-s[:-1])**pw*np.exp(fw*4*s[:-1]*(1-s[:-1]));H=(1-s[:-1])**pd*np.exp(fd*4*s[:-1]*(1-s[:-1]))
 r=d['rootLocal'];last=np.array([0.,1.,0.]);u=np.array([1.,0.,0.]);allp=[]
 for i in range(len(s)-1):
  t=unit(Cdot[i]);axis=np.cross(last,t);sine=np.linalg.norm(axis);cos=last@t
  if sine>1e-12:
   a=axis/sine;u=u*cos+np.cross(a,u)*sine+a*(a@u)*(1-cos)
  u=unit(u-t*(u@t));b=np.cross(u,t);phi=np.radians(rdeg*s[i]);a1=np.cos(phi)*u+np.sin(phi)*b;b1=np.cross(a1,t)
  allp.append(C[i]+r[:,0,None]*W[i]*a1+r[:,2,None]*H[i]*b1+r[:,1,None]*t)
  last=t
 r0=np.array(allp+[np.repeat(C[-1,None],7,axis=0)]);r0[0]=r
 assert np.isfinite(r0).all() and np.array_equal(r0[-1],np.repeat(r0[-1,:1],7,axis=0))
 return r0,C
def supports(Q,d):
 P=np.vstack((Q[:-1].reshape(-1,3),Q[-1,0]));a=P[EDGES[:,0]];b=P[EDGES[:,1]];dy=b[:,1]-a[:,1];out=[]
 for y in d['y']:
  k=(abs(dy)>1e-12)&(np.minimum(a[:,1],b[:,1])-1e-9<=y)&(np.maximum(a[:,1],b[:,1])+1e-9>=y)
  if not np.any(k):
   gap=max(P[:,1].min()-y,y-P[:,1].max(),0);qq=P[np.argmin(abs(P[:,1]-y))][[0,2]]@DIR.T;lo=qq-15-gap;hi=qq+15+gap
  else:
   q=a[k]+(b[k]-a[k])*((y-a[k,1])/dy[k])[:,None];p=q[:,[0,2]]@DIR.T;lo=p.min(0);hi=p.max(0)
  out.append(np.stack((lo,hi),axis=1))
 return np.array(out).transpose(1,0,2),np.full(len(TRAIN),P[:,1].max())
def deviation(rows,a,b,i):
 return float(np.linalg.norm(rows[i]-((1-(SS[i]-SS[a])/(SS[b]-SS[a]))*rows[a]+((SS[i]-SS[a])/(SS[b]-SS[a]))*rows[b]),axis=1).max())
def maxdev(rows,ids):
 return max((deviation(rows,a,b,i)for a,b in zip(ids[:-1],ids[1:])for i in range(a+1,b)),default=0.)
def adaptive(rows):
 # Exact conventional all-column maximum point deviation rule, as existing selectCommonSheetRows.
 keep={0,len(rows)-1};stack=[(0,len(rows)-1)]
 while stack:
  a,b=stack.pop()
  if b-a<2:continue
  worst=-1;ix=-1
  for i in range(a+1,b):
   v=deviation(rows,a,b,i)
   if v>worst:worst=v;ix=i
  if worst>TOL:keep.add(ix);stack.extend(((a,ix),(ix,b)))
 return sorted(keep)
def main():
 lock=verify_lock();d=dat();init=initialize(d);mid=(LOW+HIGH)/2;scale=(HIGH-LOW)/2;calls=0;t=time.monotonic()
 def residual(norm):
  nonlocal calls
  calls+=1
  if calls>600 or time.monotonic()-t>90:raise RuntimeError('locked fit cap; no candidate')
  x=mid+norm*scale;Q,_=rows_local(d,x);r,tp=supports(Q,d)
  return np.r_[(r-d['obs']).ravel(),tp-d['tip'],.10*(x-init)/(HIGH-LOW)]
 try:
  opt=least_squares(residual,(init-mid)/scale,bounds=(-np.ones(10),np.ones(10)),method='trf',ftol=1e-7,xtol=1e-7,gtol=1e-7,max_nfev=40,x_scale='jac')
 except RuntimeError as exc:
  wr('fit-stop.json',{'reason':str(exc),'actualForwardCalls':calls,'elapsedSeconds':time.monotonic()-t,'noCandidates':True,'preregSHA256':lock});raise
 x=mid+opt.x*scale;rows,C=rows_local(d,x);r,tp=supports(rows,d);err=np.r_[(r-d['obs']).ravel(),tp-d['tip']]
 assert np.array_equal(rows_local(d,x)[0],rows)
 tmesh=time.monotonic();B=adaptive(rows);K=len(B);U=np.rint(np.linspace(0,SAMPLES-1,K)).astype(int).tolist()
 assert len(set(U))==K and B[0]==U[0]==0 and B[-1]==U[-1]==SAMPLES-1
 world=(rows/1000@d['L']+d['C']).astype('<f4');world[0]=d['rootP'].astype('<f4')
 table={'s':SS.tolist(),'fittedAnalyticCenterLocalMM':C.tolist(),'inferredDenseRowsLocalMM':rows.tolist(),'denseRowsWorldFloat32':world.tolist(),'observationState':'Generated/inferred geometry from fitted numeric controls, not source-observed interior points. Exact known root anchor only.','rowCount':SAMPLES}
 th=wr('fitted-point-table.json',table)
 result={'preregSHA256':lock,'observationTableSHA256':sha(D/'observed-point-table.json'),'oldPriorFitSHA256':sha(PRIOR/'candidate/fit.json'),'priorAsInitializationOnly':True,'priorAdjustedInit':init.tolist(),'optimizedControls':x.tolist(),'controlNames':['x2_mm','x3_mm','z2_mm','z3_mm','deltaTravel_mm','widthTaper','widthFlare','depthTaper','depthFlare','roll_deg'],'actualForwardCalls':calls,'reportedNFEV':int(opt.nfev),'solverStatus':int(opt.status),'converged':bool(opt.success),'trainRMSEMM':float(np.sqrt(np.mean(err*err))),'trainMAEMM':float(abs(err).mean()),'trainMaxAbsMM':float(abs(err).max()),'predictedTrainIntervalsMM':r.tolist(),'predictedTipMM':tp.tolist(),'fitSeconds':tmesh-t,'fittedTableSHA256':th,'deterministicRepeatTableExact':True,'meshSelectionSeconds':time.monotonic()-tmesh,'authorToleranceProbeMM':TOL,'sampledDeviationNotHausdorff':True,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 cand={}
 rec=rd(D/'fitted-point-table.json');decoded=np.array(rec['denseRowsWorldFloat32'],dtype='<f4');assert np.array_equal(decoded,world)
 for name,ids in [('dense',list(range(SAMPLES))),('uniform',U),('adaptive',B)]:
  P,I=mesh_from_world_rows(decoded,ids)
  cand[name]={'rowIDs':ids,'rowCount':len(ids),'V':len(P),'T':len(I),'physicalP_SHA256':ah(P),'physicalI_SHA256':ah(I),'maxSampledDenseRowDeviationMM':maxdev(rows,ids),'actualRootFloat32Exact':bool(np.array_equal(P[:7],d['rootP'].astype('<f4')))}
 fitsha=wr('fit-result.json',result)
 freeze={'preregSHA256':lock,'fitResultSHA256':fitsha,'observedPointTableSHA256':sha(D/'observed-point-table.json'),'fittedTableSHA256':th,'candidates':cand,'truthAccessedInFit':False,'heldRendered':False,'sameK':len(U)==len(B),'selectionOnlyObservedDerivedDenseRows':True}
 print('FIT',wr('candidate-freeze.json',freeze),'calls',calls,'rmse',result['trainRMSEMM'],'K',K,'dev',cand['uniform']['maxSampledDenseRowDeviationMM'],cand['adaptive']['maxSampledDenseRowDeviationMM'],flush=True)
if __name__=='__main__':main()
