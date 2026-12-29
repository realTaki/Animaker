"""Evaluate actual written Float32 UV charts and original true native geometry, no layout changes."""
from source import *
from solve import lock
from PIL import Image
import time,itertools
C=cfg();G=J(D/'gates.json')
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def area(poly):
 p=np.asarray(poly,float);c=p-p[0];return float(.5*abs(np.sum(cross2(c,np.roll(c,-1,axis=0)))))
def clip(A,B):
 # Exact float64 arithmetic on candidate Float32 coordinates; clip triangle
 # CCW, zero-area/shared boundary not overlapping interior.
 BB=B if cross2(B[1]-B[0],B[2]-B[0])>0 else B[::-1];P=[A[i]for i in range(3)]
 for i in range(3):
  if not len(P):break
  x=BB[i];e=BB[(i+1)%3]-x;new=[];last=P[-1];f0=float(cross2(e,last-x))
  for p in P:
   f1=float(cross2(e,p-x))
   if (f0>=0)!=(f1>=0):
    den=f0-f1
    if den!=0:new.append(last+(f0/den)*(p-last))
   if f1>=0:new.append(p)
   last=p;f0=f1
  P=new
 return area(P)if len(P)>=3 else 0.
def aabb_filter(ids,l,h,n):
 if not len(ids):return np.empty((0,2),int)
 y=np.fromiter(sorted(ids),dtype=np.int64,count=len(ids));i=y//n;j=y%n
 ok=(np.minimum(h[i],h[j])-np.maximum(l[i],l[j])>G['aabbPositiveExtentEps']).all(1)
 return np.column_stack((i[ok],j[ok]))
def grid_candidates(T):
 n=len(T);l=T.min(1);h=T.max(1);N=G['sourceGridBroadphaseResolution'];cells=defaultdict(list)
 lower=np.clip(np.floor(l*N).astype(int),0,N-1);upper=np.clip(np.floor(h*N).astype(int),0,N-1)
 for i,(x,y)in enumerate(zip(lower,upper)):
  for a in range(x[0],y[0]+1):
   for b in range(x[1],y[1]+1):cells[(a,b)].append(i)
 key=set()
 for u in cells.values():
  for a,b in itertools.combinations(u,2):key.add(a*n+b)
  if len(key)>G['maximumUniqueAABBPairs']*10:raise RuntimeError('grid broadphase safety bound, no tuning')
 return aabb_filter(key,l,h,n)
def sweep_candidates(T):
 n=len(T);l=T.min(1);h=T.max(1);order=np.argsort(l[:,0],kind='stable');lo=l[order,0];out=[]
 for k,i in enumerate(order):
  m=np.searchsorted(lo,h[i,0]-G['aabbPositiveExtentEps'],side='left')
  if m<=k+1:continue
  j=order[k+1:m]
  ok=(np.minimum(h[i],h[j])-np.maximum(l[i],l[j])>G['aabbPositiveExtentEps']).all(1);v=j[ok];out.append(np.column_stack((np.minimum(i,v),np.maximum(i,v))))
 p=np.concatenate(out)if out else np.empty((0,2),int)
 if len(p)>G['maximumUniqueAABBPairs']:raise RuntimeError('sweep safety bound, no tuning')
 return p[np.lexsort((p[:,1],p[:,0]))]
def overlaps(T):
 a=grid_candidates(T);b=sweep_candidates(T)
 assert np.array_equal(a,b),'independent UV AABB broadphase disagreement'
 assert len(a)<=G['maximumUniqueAABBPairs']
 potential=[];out=[];max0=0.;sum0=0.
 for i in range(0,len(a),100000):
  p=a[i:i+100000];U=T[p[:,0]];V=T[p[:,1]]
  # Reorient both if needed for separating-axis prefilter. Zero sign
  # excludes shared edges only when no positive-area on other side.
  U=np.where((cross2(U[:,1]-U[:,0],U[:,2]-U[:,0])<0)[:,None,None],U[:,::-1],U)
  V=np.where((cross2(V[:,1]-V[:,0],V[:,2]-V[:,0])<0)[:,None,None],V[:,::-1],V)
  ok=np.ones(len(p),bool)
  for J,K in ((U,V),(V,U)):
   for k in range(3):
    r=J[:,(k+1)%3]-J[:,k];delta=K-J[:,k,None,:];side=cross2(r[:,None,:],delta).max(1)
    ok&=side>0.0
  for j in np.flatnonzero(ok):
   u=clip(U[j],V[j]);max0=max(max0,u);sum0+=u;potential.append((int(p[j,0]),int(p[j,1])))
   if u>G['positiveOverlapAreaEps']:out.append([int(p[j,0]),int(p[j,1]),u])
 return {'actualGridAndIndependentSweepAABBPairsExactlyEqual':True,'actualAABBPositiveExtentPairCount':len(a),'actualSATCandidateCount':len(potential),'actualPositiveOverlapPairsAboveTolerance':len(out),'actualMaximumMeasuredPositiveIntersectionAreaUV2':max0,'actualAllClippedCandidateIntersectionAreaUV2':sum0,'actualFirstPositiveOverlapWitnesses':out[:20]}
def weightstat(v,w):
 idx=np.argsort(v,kind='stable');x=v[idx];a=w[idx];c=np.cumsum(a)/a.sum()
 return {'sourceAreaWeightedMean':float(np.average(x,weights=a)),'sourceAreaWeightedP50':float(x[min(np.searchsorted(c,.5),len(x)-1)]),'sourceAreaWeightedP95':float(x[min(np.searchsorted(c,.95),len(x)-1)]),'max':float(x.max())}
def metrics(P,I,uv,loop,buv):
 P=P.astype(float);UV=uv.astype(float);p=P[I];q=UV[I];e1=p[:,1]-p[:,0];e2=p[:,2]-p[:,0];L=np.linalg.norm(e1,axis=1);tw=np.linalg.norm(np.cross(e1,e2),axis=1);h=tw/L;x=np.einsum('ij,ij->i',e1,e2)/L
 B=np.zeros((len(I),2,2));B[:,0,0]=L;B[:,0,1]=x;B[:,1,1]=h
 U=np.stack([q[:,1]-q[:,0],q[:,2]-q[:,0]],axis=2);J0=U@np.linalg.inv(B)
 sing=np.linalg.svd(J0,compute_uv=False);D0=np.linalg.det(J0);A=cross2(q[:,1]-q[:,0],q[:,2]-q[:,0]);boundary=UV[loop];A0=.5*cross2(boundary,np.roll(boundary,-1,axis=0)).sum();conv=cross2(np.roll(boundary,-1,axis=0)-boundary,np.roll(boundary,-2,axis=0)-np.roll(boundary,-1,axis=0))
 global_scale=np.sum(np.abs(A))/np.sum(tw)
 # Finite distortion for nondegenerate geometry and actual positive singular values;
 # zero/invalid flattening explicitly fail finite gate, no artificial floor.
 ok=bool(np.isfinite(sing).all()and np.all(sing[:,1]>0)and global_scale>0 and np.all(abs(D0)>0))
 if ok:
  conf=np.log(sing[:,0]/sing[:,1]);signedAreaDist=np.log(np.abs(D0)/global_scale);absArea=np.abs(signedAreaDist);w=tw*.5
  cv=weightstat(conf,w);ar=weightstat(absArea,w);area_signed_stats=weightstat(signedAreaDist,w)
 else:
  conf=np.full(len(I),np.nan);absArea=np.full(len(I),np.nan);cv=ar=area_signed_stats=None
 return {'actualUVMinMax':[[float(x)for x in UV.min(0)],[float(x)for x in UV.max(0)]],'actualMinSignedTwiceAreaUV2':float(A.min()),'actualFlippedUVFaces':int((A<0).sum()),'actualDegenerateOrBelowTwiceAreaGate':int((abs(A)<=G['minPositiveActualUVTwiceArea']).sum()),'actualFixedBoundaryFloat32MaxError':float(abs(boundary-buv).max()),'actualBoundaryStrictlyConvexMinCornerTwiceArea':float(conv.min()),'actualBoundarySignedPolygonAreaUV2':float(A0),'actualTotalSignedTriangleAreaUV2':float(.5*A.sum()),'actualSignedTriangleToBoundaryAreaAbsDifference':float(abs(.5*A.sum()-A0)),'actualFiniteJacobianDistortion':ok,'actualSourceAreaM2':float(tw.sum()*.5),'actualScaleNormalizedMeanAreaRatioUV2perM2':float(global_scale),'actualConformalLogRatioStats':cv,'actualAbsLogAreaRatioStats':ar,'actualSignedLogAreaRatioStats':area_signed_stats},conf,absArea
def confirm(role,a,x,cr):
 p=D/'candidates'/f'{role}-{a}.glb';assert S(p)==cr['actualCandidateStaticGLBSHA256'];g=PosedGLB(p)
 n,pi,na,z=next(g.surfaces());assert pi==0 and len(list(g.surfaces()))==1 and not g.doc.get('skins')and not g.doc.get('animations')
 at=z['attributes'];assert np.array_equal(raw(g,at['POSITION']),x['P'])and np.array_equal(raw(g,at['NORMAL']),x['originalN'])and np.array_equal(raw(g,at['COLOR_0']),x['originalC'])and np.array_equal(raw(g,z['indices']).reshape(-1,3).astype(int),x['I'])
 uv=raw(g,at['TEXCOORD_0']);assert uv.dtype==np.dtype('<f4')and digest(uv)==cr['actualCandidateUVFloat32SHA256']
 f=D/'private-candidate-uv'/f'{role}-{a}.npz';assert S(f)==cr['actualPrivateCandidateUVSHA256']and np.array_equal(uv,np.load(f)['uv32'])
 assert np.array_equal(g.parts()[0].points,x['P'])and np.array_equal(g.parts()[0].triangles,x['I'])
 return uv,True
if __name__=='__main__':
 for n in ('prereg.sha256','candidate-freeze.sha256'):lock(n)
 c=J(D/'candidate-receipt.json');q=J(D/'qualification.json');m,s=source();out={}
 O=D/'private-evaluation';O.mkdir(exist_ok=False);t=time.perf_counter()
 for chart in C['charts']:
  role=chart['id'];p=D/'private-source'/f'{role}.npz';assert S(p)==q['roles'][role]['actualPrivateChartInputSHA256'];x=np.load(p);i,v,I=cut(s,chart);assert np.array_equal(v,x['sourceVertexIDs'])and np.array_equal(i,x['sourceFaceIDs'])and np.array_equal(I,x['I'])and np.array_equal(s['P'][v],x['P'])
  out[role]={};vv={}
  for a in 'AB':
   cr=c['roles'][role][a];uv,exact=confirm(role,a,x,cr);T=uv.astype(float)[x['I']];ov=overlaps(T);z,conf,ar=metrics(x['P'],x['I'],uv,x['loop'],x['buv'])
   f=O/f'{role}-{a}.npz';np.savez_compressed(f,actualReadbackUV=uv,conformalLog=conf,absAreaLog=ar)
   out[role][a]={**z,**ov,'actualStandardStaticChartPINCAndOriginalFaceLineageExact':exact,'actualVisualArraySHA256':S(f),'actualCandidateReceipt':cr}
   vv[a]=uv[x['loop']];print(role,a,'conf log',z['actualConformalLogRatioStats'],'area log',z['actualAbsLogAreaRatioStats'],'overlap',ov['actualPositiveOverlapPairsAboveTolerance'],'min area',z['actualMinSignedTwiceAreaUV2'],'broadphase',ov['actualAABBPositiveExtentPairCount'],flush=True)
  assert np.array_equal(vv['A'],vv['B']);out[role]['actualCommonWrittenFloat32BoundaryExactlyIdentical']=True
 def both(f):return all(f(o[a])for o in out.values()for a in 'AB')
 absolute={
 'G1 each real source chart exact unchanged static P/I/N/C and original IDs, same exact written Float32 boundary and original boundary tolerance ≤1e-7':both(lambda z:z['actualStandardStaticChartPINCAndOriginalFaceLineageExact']and z['actualFixedBoundaryFloat32MaxError']<=G['maxBoundaryFloat32AbsoluteCoordinateError'])and all(o['actualCommonWrittenFloat32BoundaryExactlyIdentical']for o in out.values()),
 'G2 all four actual Float32 charts no flip/degenerate, min positive area, strictly convex boundary and signed area agreement':both(lambda z:z['actualFlippedUVFaces']==z['actualDegenerateOrBelowTwiceAreaGate']==0 and z['actualMinSignedTwiceAreaUV2']>G['minPositiveActualUVTwiceArea']and z['actualBoundaryStrictlyConvexMinCornerTwiceArea']>G['minPositiveBoundaryCornerTwiceArea']and z['actualSignedTriangleToBoundaryAreaAbsDifference']<=G['maxSignedAreaBoundaryPolygonDifference']and min(z['actualUVMinMax'][0])>=0 and max(z['actualUVMinMax'][1])<=1),
 'G3 independent complete geometric AABB candidate agreement and zero actual positive UV triangle intersection area above 1e-12':both(lambda z:z['actualGridAndIndependentSweepAABBPairsExactlyEqual']and z['actualPositiveOverlapPairsAboveTolerance']==0),
 'G4 every actual geometric Jacobian distortion finite, no degenerate singular map':both(lambda z:z['actualFiniteJacobianDistortion']),
 'G5 actual fixed sparse solve Float64 residual ≤1e-10 and solve/export ≤60s':both(lambda z:z['actualCandidateReceipt']['actualLinearSystemMaxResidualFloat64']<=G['maxLinearResidualFloat64']and z['actualCandidateReceipt']['actualSolveAndExportWallSeconds']<=G['maxSolveAndExportSecondsPerChartArm'])}
 cm={a:float(np.mean([o[a]['actualConformalLogRatioStats']['sourceAreaWeightedMean']for o in out.values()]))if all(o[a]['actualFiniteJacobianDistortion']for o in out.values())else None for a in 'AB'}
 compare={'C1 macro (equal chart mean) of source-area-weighted conformal log ratio improves at least10%':cm['A']is not None and cm['B']is not None and cm['B']<=cm['A']*(1-G['minMacroConformalLogMeanReductionFraction']),
 'C2 each chart source-area-weighted conformal mean log ratio nonincrease':all(o['A']['actualFiniteJacobianDistortion']and o['B']['actualFiniteJacobianDistortion']and o['B']['actualConformalLogRatioStats']['sourceAreaWeightedMean']<=o['A']['actualConformalLogRatioStats']['sourceAreaWeightedMean']*G['maxPerChartConformalLogMeanRatio']for o in out.values()),
 'C3 each chart normalized absolute log area weighted mean and P95 noninferiority <=10%':all(o['A']['actualFiniteJacobianDistortion']and o['B']['actualFiniteJacobianDistortion']and all(o['B']['actualAbsLogAreaRatioStats'][k]<=o['A']['actualAbsLogAreaRatioStats'][k]*G['maxPerChartAreaAbsoluteLogMeanAndP95Ratio']for k in ('sourceAreaWeightedMean','sourceAreaWeightedP95'))for o in out.values())}
 absolute={k:bool(v)for k,v in absolute.items()};compare={k:bool(v)for k,v in compare.items()}
 dump(D/'result.json',{'scope':'Actual fixed isolated native source two single disk chart UV parameterization, A positive uniform graph vs B actual positive mean-value weights; exact same circular source arclength boundary, original G geometry unchanged, evaluated actual ordinary static GLB Float32 UV all facets and complete independent bounds intersection check. No texture/whole atlas or authored reconstruction, no skin/morph/export judgment or physical contact claim. Two charts one source.','actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualSourceQualificationSHA256':S(D/'qualification.json'),'roles':out,'actualEqualChartMacroConformalLogMean':cm,'absolute':{'gates':absolute,'passed':sum(absolute.values()),'total':len(absolute),'strictPass':all(absolute.values())},'comparative':{'gates':compare,'passed':sum(compare.values()),'total':len(compare),'strictPass':all(compare.values())},'strictOverallPass':all(absolute.values())and all(compare.values()),'actualEvaluationWallSeconds':time.perf_counter()-t})
 print('actual gates',absolute,compare,cm,flush=True)
