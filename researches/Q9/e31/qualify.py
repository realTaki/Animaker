"""Source topology and observed training masks only; no fit, no held cameras/pose."""
from source import *
from PIL import Image
g,p,pr,raw,sel=source();r=rim(p,sel,raw,g)
T=p.points[p.triangles[sel]];X=np.asarray(r['point']);H=.00025;SZ=(640,640);xcenter=float(r['centerXY'][0]);ycenter=float(r['centerXY'][1]);zcenter=.105
# Same calibrated source-view geometry along axis, source isolated selected toe disk oracle.
# Training silhouette images exactly from current native actual selected source triangles.
def raster(tri,theta,center,zcenter,h,sz):
 a=np.radians(theta);u=np.array([np.cos(a),np.sin(a),0]);v=np.array([0.,0.,1.]);q=tri-np.array([*center,zcenter]);p=np.stack([(q@u)/h+sz[1]/2,sz[0]/2-(q@v)/h],axis=-1);mask=np.zeros(sz,bool)
 for t in p:
  d1=t[1]-t[0];d2=t[2]-t[0];det=np.linalg.det(np.stack([d1,d2],1))
  if abs(det)<1e-12:continue
  lo=np.maximum(np.ceil(t.min(0)-.5).astype(int),0);hi=np.minimum(np.floor(t.max(0)-.5).astype(int),np.array(sz[::-1])-1)
  if np.any(lo>hi):continue
  xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5);dx=xx-t[0,0];dy=yy-t[0,1];a=(dx*d2[1]-dy*d2[0])/det;b=(d1[0]*dy-d1[1]*dx)/det
  mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1]|=(a>=-1e-10)&(b>=-1e-10)&(a+b<=1+1e-10)
 return mask
angles=[0,22.5,45,67.5,90,112.5,135,157.5]
O=D/'observed';O.mkdir(exist_ok=False)
sizes=[];tops=[]
for ang in angles:
 m=raster(T,ang,[xcenter,ycenter],zcenter,H,SZ);fn=f'train-{ang:g}.png';Image.fromarray(m.astype('u1')*255).save(O/fn)
 y,x=np.where(m);tops.append(zcenter+(SZ[0]/2-y.min()-.5)*H);sizes.append({'angleDeg':ang,'path':fn,'sha256':S(O/fn),'actualMaskPixels':int(m.sum()),'observedToeMaxZPixelCenterM':tops[-1]})
tip=float(np.median(tops));zmax=float(X[:,2].max());st=zmax+np.array([.13,.38,.63,.85])*(tip-zmax);q=[]
for z in st:
 py=int(round(SZ[0]/2-(z-zcenter)/H-.5));rows=[]
 for a in sizes:
  m=np.asarray(Image.open(O/a['path']))>0;xx=np.flatnonzero(m[py]);assert len(xx)>=8
  rows.append({'angleDeg':a['angleDeg'],'loM':float((xx.min()+.5-SZ[1]/2)*H),'hiM':float((xx.max()+.5-SZ[1]/2)*H),'pixels':len(xx)})
 q.append({'stationM':float(zcenter+(SZ[0]/2-py-.5)*H),'row':py,'observations':rows})
# Tip closure center from all measured projections on a high visible row where every view has >=2 pixels.
for y in range(SZ[0]):
 if all(np.count_nonzero(np.asarray(Image.open(O/a['path']))[y])>=2 for a in sizes):
  trow=y;break
tipcenter=[]
for a in sizes:
 m=np.asarray(Image.open(O/a['path']))>0;xx=np.flatnonzero(m[trow]);tipcenter.append({'angleDeg':a['angleDeg'],'loM':float((xx.min()+.5-SZ[1]/2)*H),'hiM':float((xx.max()+.5-SZ[1]/2)*H),'pixels':len(xx)})
# Source true selected disk identification/topology and exact original retained boundary metadata.
valid=abs(abs(r['thetaStep'].sum())-2*np.pi)<1e-7 and int((r['thetaStep']*r['directedSign']<=0).sum())==0
qualification={'scope':'Actual source rim and actual calibrated part-isolated silhouette observations, no hidden source interior, no held or fit. Selected known native toe disk is oracle segmentation; original sole/outsole and remainder retained.','sourceGLBSHA256':S(P0),'sourceNode':NODE,'actualNativePart':PART,'actualSourceBootTriangles':len(p.triangles),'actualSelectedFaces':len(sel),'actualOriginalRestRimUniqueV':len(X),'actualSelectedWeldedV':len(np.unique(r['inv'][p.triangles[sel]])),'actualRimProjectionSimpleMonotonic':bool(valid),'actualRimAngularNegativeSteps':int((r['thetaStep']*r['directedSign']<=0).sum()),'actualMinAngularStepDegrees':float(np.abs(r['thetaStep']).min()*180/np.pi),'actualMaxAngularStepDegrees':float(np.abs(r['thetaStep']).max()*180/np.pi),'actualWindingDirection':r['directedSign'],'actualRimMaxWorldGapM':r['actualRimCopiesWorldGapMaxM'],'actualRimMaxOriginalRawGapM':r['actualMaxRawRimCopyPositionGapM'],'actualRimWeightL1Diff':r['actualMaxRimCoincidentWeightL1'],'actualNativeMaterial':pr['material'],'actualPrimitiveDomainAttributes':list(raw),'actualOriginalNoUVOrMorph':True,'actualSourceRimZRangeM':[float(X[:,2].min()),zmax],'actualTrainingMasks':sizes,'observedTipNearMaxZPixelCenterM':tip,'actualStationObservationCount':len(q)*8,'actualSourceBoundsOutsideFit':'No true source interior coordinates or held poses provided to fit; export uses exact source existing rim/domain only.','qualificationPass':bool(valid and r['actualMaxRimCoincidentWeightL1']<1e-7 and r['actualRimCopiesWorldGapMaxM']<1e-7 and tip>zmax+.05)}
(D/'qualification.json').write_text(json.dumps(qualification,indent=2)+'\n')
obs={'scope':'Actual observed native toe disk silhouettes only; boundary oracle provided separately.','raster':{'dimensions':list(SZ),'metersPerPixel':H,'planeCenterXY':[xcenter,ycenter],'planeCenterZ':zcenter},'actualTrainMaskFiles':sizes,'stations':q,'tipRow':trow,'actualTipCenterProjectionObservations':tipcenter,'tipZ':tip,'actualRimZMax':zmax,'actualOrderedBoundary':X.tolist(),'actualRimOriginalRawIDs':r['rawIDs'].tolist(),'actualRimDirectedSign':r['directedSign'],'actualRimCenterXY':r['centerXY'].tolist(),'actualRimThetaSteps':r['thetaStep'].tolist()}
(O/'observations.json').write_text(json.dumps(obs,indent=2)+'\n')
print('qual',qualification)
print('tip',tip,'stations',[(x['stationM'],[y['pixels']for y in x['observations']])for x in q])
