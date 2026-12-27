"""Private HJT part4 inverse exercise: actual 2D mask -> independent editable
open optical patches; compare fixed parameter plane and quadratic depth.
No game source mesh, texture, GT depth or held used in fitting.
"""
import numpy as np
from scipy.optimize import lsq_linear
from scipy import ndimage as nd
import cv2
def signed_area(p):return .5*float(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def boundary_mesh(mask,subdivide=True):
 # Upsample pixel cells, not source mesh. Contour approximates pixel-cell
 # perimeter to <=.125 px before fixed .5 px Douglas-Peucker simplification.
 a=cv2.resize(mask.astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST)
 cont,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 assert len(cont)==1,'expected one observed connected optical component'
 q=(cv2.approxPolyDP(cont[0],2.,True)[:,0].astype(float)+.5)/4
 q-=320
 if signed_area(q)<0:q=q[::-1].copy()
 assert len(q)>=3 and len(np.unique(q,axis=0))==len(q)
 # Ear clipping preserves true concave boundary, unlike convex hull.
 order=list(range(len(q)));F=[]
 for _ in range(len(q)**2):
  if len(order)==3:F.append(order.copy());break
  picked=False
  for k,b in enumerate(order):
   a=order[k-1];c=order[(k+1)%len(order)];A,B,C=q[[a,b,c]]
   if cross2(B-A,C-A)<=1e-9:continue
   ids=[i for i in order if i not in [a,b,c]]
   p=q[ids];v0=cross2(B-A,p-A);v1=cross2(C-B,p-B);v2=cross2(A-C,p-C)
   if np.any((v0>=-1e-9)&(v1>=-1e-9)&(v2>=-1e-9)):continue
   F.append([a,b,c]);order.pop(k);picked=True;break
  if not picked:raise ValueError('non-simple or degenerate mask polygon')
 else:raise ValueError('ear clipping failed')
 T=np.asarray(F,int);assert len(T)==len(q)-2
 if not subdivide:return q,T,{'observedFrontPixels':int(mask.sum()),'original2DContourPoints':len(cont[0]),'simplifiedBoundaryVertices':len(q),'meshFrontAreaPx2':signed_area(q)}
 # One fixed shared-edge subdivision makes the very same topology usable
 # for shallow quadratic surface; no arbitrary face target, no loose seams.
 P=q.tolist();ed={};F=[]
 def mv(a,b):
  k=tuple(sorted((a,b)))
  if k not in ed:ed[k]=len(P);P.append(((q[a]+q[b])/2).tolist())
  return ed[k]
 for a,b,c in T:
  u,v,w=mv(a,b),mv(b,c),mv(c,a);F.extend([[a,u,w],[u,b,v],[v,c,w],[u,v,w]])
 P=np.array(P,float);F=np.array(F,int)
 ar=cross2(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
 assert (ar>1e-10).all()
 assert abs(ar.sum()/2-signed_area(q))<1e-8
 return P,F,{'observedFrontPixels':int(mask.sum()),'original2DContourPoints':len(cont[0]),'simplifiedBoundaryVertices':len(q),'meshFrontAreaPx2':float(ar.sum()/2)}
def intervals(row):
 p=np.r_[False,row,False].astype(np.int8);a=np.flatnonzero(np.diff(p))
 return list(zip(a[::2],a[1::2]))
def feature(xy,center,radii,model):
 q=(np.asarray(xy)-center)/radii
 x,y=q[...,0],q[...,1];one=np.ones_like(x)
 basis=[one,x,y]
 if model=='quadratic':basis.extend([x*x,x*y,y*y])
 return np.stack(basis,axis=-1)
def correspondence(front,obs,angles):
 # Input mask is the visible component for this instance only. No true 3D
 # correspondence. Under front-facing monotone row projection, contour
 # interval boundaries at equal y are ordered correspondences. Missing or
 # different interval counts are unknown; never force a false match.
 y,x=np.nonzero(front);yy=np.arange(y.min()+1,y.max(),2);rows=[];d=[]
 for a in angles:
  t=obs[a]
  area=int(t.sum());used=0;missing=0;split=0
  if area<.12*front.sum():
   d.append(dict(yaw=a,visiblePixels=area,excluded='grazing/hidden <12% front area'));continue
  for y in yy:
   l=intervals(front[y]);r=intervals(t[y])
   if not l:continue
   if not r:missing+=1;continue
   if len(l)!=len(r):split+=1;continue
   for p,q in zip(l,r):
    if p[1]-p[0]<2 or q[1]-q[0]<1:continue
    for x,X in zip(p,q):
     rows.append(dict(yaw=a,source=[float(x)-320,float(y)+.5-320],target=float(X)-320))
     used+=1
  d.append(dict(yaw=a,visiblePixels=area,acceptedBoundaryCorrespondences=used,missingRows=missing,differentIntervalRows=split))
 return rows,d
def fit_depth(front,obs,angles,model,zprior):
 y,x=np.nonzero(front);center=np.array([(x.min()+x.max()+1)/2,(y.min()+y.max()+1)/2])-320
 radii=np.array([max(1.,(x.max()-x.min()+1)/2),max(1.,(y.max()-y.min()+1)/2)])
 K=3 if model=='plane'else 6
 rows,info=correspondence(front,obs,angles);A=[];B=[];weights=[]
 # Correlation-aware weight: each source observed row-side instance has
 # total weight <=1 across all visible camera views.
 from collections import Counter
 count=Counter(tuple(q['source'])for q in rows)
 for q in rows:
  s=np.asarray(q['source']);t=np.deg2rad(q['yaw']);a=-np.sin(t)*feature(s,center,radii,model)
  b=q['target']-s[0]*np.cos(t)+np.sin(t)*zprior
  A.append(a);B.append(b);weights.append(1/count[tuple(q['source'])])
 A=np.asarray(A);B=np.asarray(B);w0=np.asarray(weights)
 Q=A*np.sqrt(w0[:,None]);sv=np.linalg.svd(Q,compute_uv=False);rank=np.linalg.matrix_rank(Q);cond=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
 meta={'parameters':K,'rank':int(rank),'condition':cond,'sourceXYCenterPx':center.tolist(),'sourceXYHalfExtentsPx':radii.tolist(),'genericPriorZPx':zprior,'correspondences':len(rows),'sourceUniqueBoundaryPoints':len(count),'trainViews':info}
 if len(rows)<max(20,K*3)or rank<K or cond is None or cond>1000 or len(set(q['yaw']for q in rows))<2:
  meta['rejected']='insufficient actual registered 2D row observations';return None,meta,None,None
 # Broad physically meaningful normalized bounds (fixed before any 3D
 # readback). Intercept shift [-240,240], remaining depth sag at unit
 # local coordinate [-60,60]px. Robust pseudo-Huber IRLS with plus fixed
 # ridge. Curvature penalty is fixed modestly higher than affine slope.
 reg=np.diag([.03,.05,.05]+([.15,.15,.15]if model=='quadratic'else []))
 lo=np.r_[-240.,np.full(K-1,-60.)];hi=np.r_[240.,np.full(K-1,60.)]
 d=np.zeros(K)
 for _ in range(8):
  e=A@d-B;rob=(1+(e/2.)**2)**(-.25);weight=np.sqrt(w0)*rob
  fit=lsq_linear(np.r_[A*weight[:,None],reg],np.r_[B*weight,np.zeros(K)],bounds=(lo,hi),tol=1e-10,max_iter=100)
  if not fit.success:raise ValueError('depth fit did not converge')
  d=fit.x
 # Detect invalid front-facing monotone mapping assumptions on the matched
 # endpoints, not source depth. Actual visibility is later rendered.
 invalid=0
 for q in rows:
  xx=(q['source'][0]-center[0])/radii[0];yy=(q['source'][1]-center[1])/radii[1]
  dz=(d[1]+(2*d[3]*xx+d[4]*yy if K==6 else 0.))/radii[0];a=np.deg2rad(q['yaw'])
  invalid+=int(np.cos(a)-np.sin(a)*dz<=0)
 meta.update(coefficientsPx=d.tolist(),unweightedFitBoundaryMAEPx=float(np.mean(abs(A@d-B))),badMonotoneRows=invalid)
 # Deliberately report candidates with >10% invalid row correspondence as
 # failed without claiming a model. Shape reconstructed from 2D only.
 if invalid>.1*len(rows):meta['rejected']='monotone optical projection invalid for >10% training rows';return None,meta,None,None
 return d,meta,center,radii
