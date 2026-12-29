"""One matched actual native shoulder experiment: radial-only vs full 3D displacement.
Reads only visible calibrated observations and shared source-assisted rim chart/weights.
No evaluator-private native interior or held access. Eight fixed proposal iterations each.
"""
from pathlib import Path
import numpy as np,json,hashlib,time,sys
from scipy.linalg import lstsq
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();C=np.load(D/'common-chart.npz');P0=C['P'];F=C['F'];W=C['W'];interior=C['interior'];boundary=C['boundary'];rad=C['radial'];L=C['L'];te=C['tangentEdges'];tn=C['tangentNormals'];obs=D/'observation'
cfg=json.load(open(obs/'packet.json'));assert cfg['actualPatchAreaQualificationPass']and cfg['actualRimTangentQualificationPass']
Y=[];N=[]
for i in range(6):
 a=np.load(obs/f'visible-{i}.npz');assert len(a['P'])==850;Y.append(a['P']);N.append(a['N'])
Y=np.concatenate(Y);N=np.concatenate(N);assert np.max(abs(np.linalg.norm(N,axis=1)-1))<1e-6
# Exhaustive deterministic closest actual point-triangle projection from visible training points
# to current candidate faces. No source triangle/target interior indices used.
def nearest(Q,P):
 triangles=P[F];A=triangles[:,0];B=triangles[:,1];C=triangles[:,2];E=B-A;G=C-A
 e=(E*E).sum(1);g=(G*G).sum(1);eg=(E*G).sum(1);den=e*g-eg**2;assert den.min()>1e-18
 ids=[];bcs=[];ds=[]
 for st in range(0,len(Q),192):
  q=Q[st:st+192];Z=q[:,None]-A;u=(Z*E).sum(2);v=(Z*G).sum(2)
  b1=(u*g-v*eg)/den;b2=(v*e-u*eg)/den;b0=1-b1-b2
  bary=np.stack([b0,b1,b2],-1);point=np.einsum('nfi,fid->nfd',bary,triangles);d=np.sum((point-q[:,None])**2,axis=2);d[(bary<0).any(2)]=np.inf
  for j,k in ((0,1),(1,2),(2,0)):
   p0=triangles[:,j];d0=triangles[:,k]-p0;u0=np.clip(((q[:,None]-p0)*d0).sum(2)/np.sum(d0*d0,1),0,1)
   h=p0+u0[:,:,None]*d0;d1=np.sum((h-q[:,None])**2,axis=2);win=d1<d
   bb=np.zeros_like(bary);bb[:,:,j]=1-u0;bb[:,:,k]=u0;bary[win]=bb[win];d[win]=d1[win]
  best=np.argmin(d,axis=1);ids.extend(best);bcs.extend(bary[np.arange(len(q)),best]);ds.extend(d[np.arange(len(q)),best])
 return np.asarray(ids),np.asarray(bcs),np.sqrt(np.asarray(ds))
# Same graph/harmonic weight matrix and same regularized geometric correction objective.
def basis(arm):
 if arm=='A':
  p=np.zeros((len(P0),3,len(interior)))
  for k,i in enumerate(interior):p[i,:,k]=rad[i]
 else:
  p=np.zeros((len(P0),3,len(interior)*3))
  for k,i in enumerate(interior):p[i,:,3*k:3*k+3]=np.eye(3)
 return p
def build_rows(P,D0):
 face,bary,dist=nearest(Y,P);base=P0[F[face]];b0=np.einsum('ni,nij->nj',bary,base)
 G=np.einsum('ni,nicp->ncp',bary,D0[F[face]]) # N x3 x degrees
 target=Y-b0
 # Fixed robust weighting: radius5mm Huber weight; no source outlier selection or hidden data.
 w=np.sqrt(np.minimum(1,.005/np.maximum(dist,1e-15))/len(Y))
 Hp=(G*w[:,None,None]).reshape(-1,G.shape[2]);yp=(target*w[:,None]).ravel()
 plane=np.einsum('nc,ncp->np',N,G);v=np.einsum('nc,nc->n',N,target)
 Hn=plane*(np.sqrt(.5)*w[:,None]);yn=v*np.sqrt(.5)*w
 # All 36 true observed exterior tangent planes, anchored at exact source-assisted rim midpoint.
 i,j,k=te.T;mid=(P0[i]+P0[j])/2;Ht=np.einsum('nc,ncp->np',tn,D0[k]);yt=np.einsum('nc,nc->n',tn,mid-P0[k]);tweight=np.sqrt(.30/len(te));Ht*=tweight;yt*=tweight
 # Smooth displacement in same actual graph, independent of A/B degrees.
 z=D0.shape[2];Dseg=np.einsum('nv,vcp->ncp',L[interior],D0).reshape(-1,z);Dl=D0[interior].reshape(-1,z)
 H=np.vstack([Hp,Hn,Ht,np.sqrt(.10/len(interior))*Dseg,np.sqrt(.025/len(interior))*Dl]);rhs=np.r_[yp,yn,yt,np.zeros(Dseg.shape[0]+Dl.shape[0])]
 return H,rhs,dist
def geom(P):
 q=P[F];cr=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);ar=np.linalg.norm(cr,axis=1);return cr,ar
def fit(arm):
 D0=basis(arm);P=P0.copy();rows=[];T=time.monotonic();_,_,d0=nearest(Y,P);prevcr,prevarea=geom(P)
 for i in range(8):
  ts=time.monotonic();H,rhs,dd=build_rows(P,D0)
  z,_,rank,_=lstsq(H,rhs,lapack_driver='gelsy');assert rank==D0.shape[2]and np.isfinite(z).all()
  target=np.einsum('vcp,p->vc',D0,z);nm=np.linalg.norm(target,axis=1);target*=np.minimum(1,.018/np.maximum(nm,1e-30))[:,None]
  step=target-(P-P0);s=np.linalg.norm(step,axis=1);step*=np.minimum(1,.006/np.maximum(s,1e-30))[:,None]
  accept=None
  for factor in (1.,.5,.25,.125):
   q=P+factor*step;q[boundary]=P0[boundary]
   cr,ar=geom(q);dot=np.einsum('ij,ij->i',cr,prevcr)/np.maximum(ar*prevarea,1e-30)
   if ar.min()>=1e-8 and dot.min()>0:
    accept=(q,cr,ar,factor,float(dot.min()));break
  if accept is None:factor=0;mindot=1.
  else:P,prevcr,prevarea,factor,mindot=accept
  rows.append({'iteration':i+1,'actualRank':int(rank),'actualCurrentTrainPointToTriangleRMSMm':float(np.sqrt(np.mean(dd**2))*1000),'actualAcceptedGeometricStepFactor':factor,'actualMinIncrementalTriangleNormalDot':mindot,'actualNativeMaxPDeltaMm':float(np.max(np.linalg.norm(P-P0,axis=1))*1000),'seconds':time.monotonic()-ts})
  print(arm,rows[-1],flush=True)
 assert np.array_equal(P[boundary],P0[boundary]) and np.max(np.linalg.norm(P-P0,axis=1))<=.018+1e-10
 _,_,d1=nearest(Y,P)
 i,j,k=te.T;mid=(P0[i]+P0[j])/2
 def tang(p):return float(np.sqrt(np.mean(np.einsum('ij,ij->i',tn,p[k]-mid)**2))*1000)
 name='A-radial'if arm=='A'else'B-nonaxis';np.savez_compressed(D/(name+'-geometry.npz'),P=P,F=F,W=W,boundary=boundary,rim0ObservedOrder=C['rim0ObservedOrder'],rim1ObservedOrder=C['rim1ObservedOrder'])
 res={'arm':arm,'actualGeometrySHA256':sha(D/(name+'-geometry.npz')),'actualSourceTrainVisiblePoints':len(Y),'actualDOF':D0.shape[2],'commonChartSHA256':sha(D/'common-chart.npz'),'actualInitialTrainPointToTriangleRMSMm':float(np.sqrt(np.mean(d0**2))*1000),'actualFinalTrainPointToTriangleRMSMm':float(np.sqrt(np.mean(d1**2))*1000),'actualInitialExteriorTangentPlaneResidualRMSMm':tang(P0),'actualFinalExteriorTangentPlaneResidualRMSMm':tang(P),'actualFinalMaxDisplacementMm':float(np.max(np.linalg.norm(P-P0,axis=1))*1000),'actualFinalMaxAxialDisplacementMm':float(np.max(np.abs((P-P0)[:,0]))*1000),'actualFixed8IterationRows':rows,'actualWallSeconds':time.monotonic()-T}
 (D/(name+'-fit.json')).write_text(json.dumps(res,indent=2)+'\n');print(name,res['actualFinalTrainPointToTriangleRMSMm'],res['actualFinalExteriorTangentPlaneResidualRMSMm'],res['actualWallSeconds'],flush=True)
fit('A');fit('B')
