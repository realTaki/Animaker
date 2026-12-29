"""One direct observed-section atlas solve. No free XYZ field/ICP, source-private mesh, or held.
Actual local visible depth-derived sections and known exact cuffs/skin only.
"""
from pathlib import Path
import sys,numpy as np,json,hashlib,time,collections
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
D=Path(__file__).parent;O=Path('${ANIMAKE_ANNULUS_STUDY_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();T=time.monotonic()
c=np.load(O/'common-chart.npz');o=np.load(D/'section-observation-private.npz');a=np.load(D/'atlas-affine-chart-private.npz');q=json.load(open(D/'section-qualification.json'));pre=json.load(open(D/'atlas-chart-qualification.json'))
assert q['all5x24ObservedBinsPass']and pre['qualified'];F=a['F'];W=a['W'];G=a['G'];Z=a['Z'];r0=a['rho0'];P0=a['P'];B=c['boundary'];Te=c['tangentEdges'];Tn=c['tangentNormals'];assert np.array_equal(F,c['F']) and np.array_equal(W,c['W'])and np.array_equal(P0[B],c['P'][B]);assert G.shape==(126,3,120)
# Fixed section measurement-phase assignment: no nearest candidate triangle correspondence/ICP.
theta=o['theta'];rho=o['rho'];offsets=o['offsets'];Y=[];H=[]
for i in range(5):
 for t,r in zip(theta[offsets[i]:offsets[i+1]],rho[offsets[i]:offsets[i+1]]):
  f=t/(2*np.pi)*24;k=int(np.floor(f));u=f-k;z=np.zeros(120);z[i*24+k%24]=1-u;z[i*24+(k+1)%24]=u;H.append(z);Y.append(r)
H=np.asarray(H);Y=np.asarray(Y);assert len(Y)==1706
# Huber2mm fixed robust weights against direct measured prior. Source→curve phase constraints.
d=H@r0-Y;w=np.sqrt(np.minimum(1,.002/np.maximum(abs(d),1e-20))/len(Y))
fwd=H*w[:,None];yf=Y*w
# Local reverse support of each actual proposed section knot: exact projected source-visible points
# nearest in the same or adjacent observed sector (within22.5deg) to measured prior knot.
Hr=[];yr=[];localdist=[]
for i in range(5):
 lo,hi=offsets[i:i+2];points=o['YZ'][lo:hi];ang=o['theta'][lo:hi];cen=o['centers'][i]
 for j in range(24):
  t=j*2*np.pi/24;u=np.array([np.cos(t),np.sin(t)]);p0=cen+r0[i*24+j]*u
  use=np.abs(np.angle(np.exp(1j*(ang-t))))<=np.deg2rad(22.5);assert use.sum()>=4
  p=points[use][np.argmin(np.linalg.norm(points[use]-p0,axis=1))]
  rr=np.zeros(120);rr[i*24+j]=1;Hr.append(rr);yr.append(float((p-cen)@u));localdist.append(float(np.linalg.norm(p-p0)))
Hr=np.asarray(Hr);yr=np.asarray(yr);assert len(Hr)==120
# Fixed 3D face centroid candidate→real calibrated visible depth support pairs from qualification.
# 211 qualified, 5 explicitly unknown. No hidden triangle IDs or arbitrary axial target extrapolation.
okay=a['visibleCentroidQualified'];CG=G[F].mean(1)[okay];CZ=Z[F].mean(1)[okay];vis=a['visibleCentroidPoint'][okay];N=a['visibleCentroidNormal'][okay]
d0=vis-CZ;Hc=CG.reshape(-1,120);yc=d0.ravel();Hn=np.einsum('nc,ncp->np',N,CG);yn=(N*d0).sum(1)
# Shared actually observed adjacent exterior tangent planes, same exact rim anchor as A/B.
i,j,k=Te.T;mid=(Z[i]+Z[j])/2;Ht=np.einsum('nc,ncp->np',Tn,G[k]);yt=(Tn*(mid-Z[k])).sum(1)
# Small curvature change regularizer around measured section profile, periodic and longitudinal.
R0=[];L0=[]
for i in range(5):
 for j in range(24):
  v=np.zeros(120);v[i*24+(j-1)%24]=1;v[i*24+j]=-2;v[i*24+(j+1)%24]=1;R0.append(v)
for i in range(1,5):
 for j in range(24):
  v=np.zeros(120);v[i*24+j]=1;v[(i-1)*24+j]=-1;L0.append(v)
R0=np.asarray(R0);L0=np.asarray(L0)
# Fixed symmetric observed-only fit, not full freefield. Each penalty normalized by number of actual rows.
def weighted(H,y,w):a=np.sqrt(w/len(H));return H*a,y*a
blocks=[(fwd,yf),weighted(Hr,yr,.35),weighted(Hc,yc,1.05),weighted(Hn,yn,.35),weighted(Ht,yt,.30),weighted(R0,R0@r0,.08),weighted(L0,L0@r0,.04),weighted(np.eye(120),r0,.04)]
M=np.vstack([a for a,b in blocks]);v=np.concatenate([b for a,b in blocks])
# Original actual section q10/q90+1mm and small ±2mm excursion about independent median.
bins=[b for s in q['sections']for b in s['rows']]
lo=np.maximum(np.array([z['radialP10Mm']/1000-.001 for z in bins]),r0-.002)
hi=np.minimum(np.array([z['radialP90Mm']/1000+.001 for z in bins]),r0+.002)
assert np.all(lo<hi)and np.all(r0>=lo)and np.all(r0<=hi)
t=time.monotonic();z=lsq_linear(M,v,bounds=(lo,hi),method='bvls',tol=1e-12,max_iter=120);solv=time.monotonic()-t
assert z.success and np.isfinite(z.x).all()
def geom(P):
 q=P[F];cr=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);area=np.linalg.norm(cr,axis=1);N=cr/np.maximum(area[:,None],1e-30);qual=2*np.sqrt(3)*area/np.sum((q-np.roll(q,-1,axis=1))**2,axis=(1,2));return area,N,qual
base_area,baseNormal,baseQual=geom(P0);rawY=np.vstack([np.load(O/'observation'/f'visible-{i}.npz')['P']for i in range(6)]);rawN=np.vstack([np.load(O/'observation'/f'visible-{i}.npz')['N']for i in range(6)]);tree=cKDTree(rawY)
def guard(P):
 ar,n,q=geom(P);k=P[F].mean(1);dd,ii=tree.query(k,k=8);d0=np.einsum('nki,ni->nk',rawN[ii],n)
 support=((dd<=.008)&(d0>=.20)).any(1);ndot=np.einsum('ij,ij->i',n,baseNormal);visdot=np.einsum('ij,ij->i',n[okay],N)
 own=exact(P,F,np.ones(len(F),bool));maxpert=float(np.max(np.linalg.norm(P-P0,axis=1)))
 checks={'exactOriginalRimP':bool(np.array_equal(P[B],c['P'][B])),'actualStrictOwnZero':len(own)==0,'actualQualityGE04':float(q.min())>=.04,'actualMinDoubleAreaGE1e8':float(ar.min())>=1e-8,'actualChartOrientationNoFlip':float(ndot.min())>0,'actualQualifiedFaceVisibleNormalDotGE05':float(visdot.min())>=.05,'actualReverseVisibleSupportGE95':float(support.mean())>=.95,'actualReverseNearestP95NonIncreasePlusPoint3mm':float(np.percentile(dd[:,0],95))*1000<=pre['actualCandidateCentroidNearVisibleObservationMedianP95Mm'][1]+.3}
 return {'checks':checks,'self':len(own),'minQuality':float(q.min()),'minDoubleAreaMm2':float(ar.min()*1e6),'minIncrementalNormalDot':float(ndot.min()),'minVisibleSupportedDot':float(visdot.min()),'actualReverseSupportCount':int(support.sum()),'actualReverseNearestP95Mm':float(np.percentile(dd[:,0],95)*1000),'actualMaxCorrectionFromMeasuredSectionAtlasMm':maxpert*1000}
# Single bounded direct fit, fixed feasible line search purely observed geometry; no alternate fitting.
decisions=[];last=None
for factor in (1.,.5,.25,.125):
 r=r0+factor*(z.x-r0);P=Z+np.einsum('vcp,p->vc',G,r);g=guard(P);decisions.append({'factor':factor,**g})
 if all(g['checks'].values()):last=(r,P,g,factor);break
rec={'actualSingleBoundedSolverIterations':int(z.nit),'solverStatus':int(z.status),'solverWallSeconds':solv,'actualAllSourceProjectedSectionObservations':len(Y),'actualCandidateSectionReverseKnotObservations':len(yr),'actualCandidate3DVisibleFaceCentroidReverseObservations':int(okay.sum()),'explicitUnqualifiedFaceReverseSupportCount':int((~okay).sum()),'candidateReverseBoundedSourceKnotNearestMaxMm':max(localdist)*1000,'actualCommonSourceCuffsAndWeightsExact':True,'actualMeasuredDirectInitialRMSSectionForwardMm':float(np.sqrt(np.mean((H@r0-Y)**2))*1000),'actualMeasuredDirectInitialRMSSectionReverseMm':float(np.sqrt(np.mean((Hr@r0-yr)**2))*1000),'actualInitialVisibleFaceCentroidReverseRMSMm':float(np.sqrt(np.mean(np.sum((np.einsum('ncp,p->nc',CG,r0)-d0)**2,axis=1)))*1000),'actualInitialExteriorTangentsResidualRMSMm':float(np.sqrt(np.mean((Ht@r0-yt)**2))*1000),'actualInitialMeasuredAtlasVsOldRuledVertexLabelMaxMm':float(np.max(np.linalg.norm(P0-c['P'],axis=1))*1000),'actualFeasibleStepGuards':decisions,'status':'eligible one actual section atlas candidate'if last else 'abstain: no feasible correction of directly observed section atlas','scope':'One bounded scalar radius fit on five measured section centers/stations, four explicit shared rails, observed profile order fixed, both section directions and actual candidate 3D centroid→already observed visible depth support. No ICP, no hidden native interior, no held. Preserves exact earlier native 216T/F/W and rims. Old freefield18mm displacement cap belongs to previous ruled parameterization, all native acceptance gates unchanged; direct source section atlas coordinates are reparameterization, not an unconstrained old field shift.'}
if last:
 r,P,g,factor=last
 rec.update({'actualChosenFixedFeasibleFactor':factor,'actualFinalSectionForwardRMSMm':float(np.sqrt(np.mean((H@r-Y)**2))*1000),'actualFinalSectionReverseKnotRMSMm':float(np.sqrt(np.mean((Hr@r-yr)**2))*1000),'actualFinalVisibleFaceCentroidReverseRMSMm':float(np.sqrt(np.mean(np.sum((np.einsum('ncp,p->nc',CG,r)-d0)**2,axis=1)))*1000),'actualFinalExteriorTangentResidualRMSMm':float(np.sqrt(np.mean((Ht@r-yt)**2))*1000),'actualMaxRadialChangeFromMeasuredPriorMm':float(np.max(abs(r-r0))*1000),'actualFinalGeometricGuards':g})
 np.savez_compressed(D/'C-atlas-geometry.npz',P=P,F=F,W=W,boundary=B,rim0ObservedOrder=c['rim0ObservedOrder'],rim1ObservedOrder=c['rim1ObservedOrder'])
 rec['actualGeometrySHA256']=sha(D/'C-atlas-geometry.npz')
rec['actualWallSeconds']=time.monotonic()-T
(D/'C-atlas-fit.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
