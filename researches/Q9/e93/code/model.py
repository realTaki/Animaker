"""Exact source-neutral anatomical top-view hand landmark and original digit ownership evidence."""
from native_body import *
from PIL import Image
DIGITS=('Little','Ring','Middle','Index','Thumb')
PALM_X=(.525,.540)
WRIST=(.505,.525)
HELD=((0,0),(35,35),(-35,35),(90,30),(-90,30),(0,-35))
def topcam():return Camera(CENTER,SPAN,0,90,(N,N))
def heldcam(y,p):return Camera(CENTER,SPAN,y,p,(N,N))
def render(g,P,C):
 h,bc,d=raster(C(P),g['T'],C.size,one_sided=False);return h,d
def mask(g,P,C):return render(g,P,C)[0]>=0
def world_pixels():
 yy,xx=np.mgrid[:N,:N];return np.stack((CENTER[0]+(xx+.5-N/2)*SPAN/N,CENTER[2]+(yy+.5-N/2)*SPAN/N),axis=-1)
def smooth(u):
 q=np.clip(u,0.,1.);return q*q*(3-2*q)
def wristfade(x):return smooth((np.asarray(x)-WRIST[0])/(WRIST[1]-WRIST[0]))
def memberships(g):
 P=g['P'];loc=P[:,0]>WRIST[0];W=g['nativeWeights'];total=np.sum(np.stack(list(W.values())),axis=0);assert np.all(np.isfinite(np.stack(list(W.values()))[:,loc]))and np.min(np.stack(list(W.values()))[:,loc])>=0 and np.min(total[loc])>0
 norm=np.divide(1.,total,out=np.zeros_like(total),where=np.isfinite(total)&(total>0));groups={};meta={}
 for k in DIGITS:
  names=[k+j+'_L'for j in ('Proximal','Intermediate','Distal')];a,b,c=[W[n] for n in names];ww=(a+b+c)*norm
  # Actual known raw skin owner centroid in source top x/z. Only original neutral positive hand support.
  rootMask=loc&(a>.5);distMask=loc&(c>.5);assert rootMask.sum()>=10 and distMask.sum()>=10
  root=np.average(P[rootMask][:,[0,2]],axis=0,weights=a[rootMask]);dist=np.average(P[distMask][:,[0,2]],axis=0,weights=c[distMask]);u=dist-root;u=u/np.linalg.norm(u);v=np.array([-u[1],u[0]]);xy=P[distMask][:,[0,2]];z=xy@u;tip=xy[z>=z.max()-.0015].mean(0)
  groups[k]=ww;meta[k]={'actualOriginalDigitBoneNames':names,'knownRootWeightedCentroidXZ':root.tolist(),'knownDistalWeightedCentroidXZ':dist.tolist(),'knownOriginalNeutralTipROIAnchorXZ':tip.tolist(),'knownDigitAxisXZ':u.tolist(),'knownPerpAxisXZ':v.tolist(),'actualProximalOwnerV':int(rootMask.sum()),'actualDistalOwnerV':int(distMask.sum()),'actualLocalDigitOwnershipSHA':ah(ww[loc]),'actualKnownLocalDigitOwnedV':int((ww[loc]>.01).sum())}
 return groups,meta,{'actualLocalNativeV':int(loc.sum()),'actualLocalOriginalSkinWeightSumMin':float(total[loc].min()),'actualLocalOriginalSkinWeightSumMax':float(total[loc].max()),'actualLocalOriginalSkinWeightsFiniteNonnegative':True}
def top_observe(a,meta):
 assert a.shape==(N,N);x=world_pixels();points=[];details=[]
 # Fixed neutral-source tip ROIs: +/-9mm along observed tip axis, +/-6mm transverse.
 # Far support at actual source pixel centers, near-tip band1mm physical.
 for k in DIGITS:
  q=meta[k];anc=np.asarray(q['knownOriginalNeutralTipROIAnchorXZ']);u=np.asarray(q['knownDigitAxisXZ']);v=np.asarray(q['knownPerpAxisXZ']);z=x-anc
  s=np.einsum('ijk,k->ij',z,u);t=np.einsum('ijk,k->ij',z,v);valid=a&(abs(s)<=.009)&(abs(t)<=.006)
  assert int(valid.sum())>=35,(k,'tip source support')
  last=float(s[valid].max());band=valid&(s>=last-.001);h=t[band]
  assert -0.004<last<.0085 and len(h)>=5 and h.min()>-.0058 and h.max()<.0058,(k,'clipped or insufficient near-tip band',last,len(h),h.min(),h.max())
  point=anc+u*last+v*np.mean(h);points.append(point.tolist());details.append({'name':k+'_tip','actualForemostSupportMM':last*1000,'actualNearTipBandPixels':int(len(h)),'actualNearTipLateralSpanMM':float(np.ptp(h)*1000),'actualSupportXZ':point.tolist()})
 for px in PALM_X:
  k=int(np.rint(N/2+(px-CENTER[0])*N/SPAN-.5));y=np.flatnonzero(a[:,k]);assert len(y)>10 and np.all(np.diff(y)==1) and y[0]>0 and y[-1]<N-1,(px,'palm source interval not contiguous')
  xx=CENTER[0]+(k+.5-N/2)*SPAN/N
  lo,hi=CENTER[2]+(np.array([y[0],y[-1]+1])-N/2)*SPAN/N
  for name,zz in [('lo',lo),('hi',hi)]:
   p=[float(xx),float(zz)];points.append(p);details.append({'name':f'palm_{px:.3f}_{name}','actualSupportXZ':p,'physicalStationX':float(xx),'pixelColumn':k,'actualSourcePalmWidthMM':float((hi-lo)*1000)})
 return {'actualTopPlaneLandmarkNames':[v['name']for v in details],'actualTopObservedXZ':points,'details':details,'physicalPixelMM':SPAN/N*1000}
def observed_qualification(n,t):
 a,b=np.asarray(n['actualTopObservedXZ']),np.asarray(t['actualTopObservedXZ']);x=np.linalg.norm(b-a,axis=1)*1000
 return {'actualFiveTipMovementMM':x[:5].tolist(),'actualFourPalmSupportMovementMM':x[5:].tolist(),'actualTipMaxMM':float(x[:5].max()),'actualSourceChangedLandmarksAtLeast05MM':int((x>=.5).sum()),'actualSourceMaxObservedMM':float(x.max()),'eligible':bool((x>=.5).sum()>=3 and x[:5].max()>=1 and x.max()<=7)}
