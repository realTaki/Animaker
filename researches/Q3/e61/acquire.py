"""Source-only acquisition: actual native short accent, no held cameras or fitting."""
from common import *
def main():
 lock=verify_lock();st=time.monotonic();S,c,old=native();cams=[];masks=[];summ=[];tips=[]
 for y in TRAIN:
  cam=S.root_cam(c,y);hit,_=S.isolated(c,cam);m=hit>=0;yy,xx=np.where(m);assert len(yy)>0
  borders=[int(yy.min()),int(yy.max()),int(xx.min()),int(xx.max())]
  tip=(ROW0-(yy.min()+.5))*PIX;tipEdge=(ROW0-yy.min())*PIX
  summ.append(dict(yaw=y,sourcePixels=int(m.sum()),boundsYX=borders,maskSHA256=ah(m),tipCenterMM=float(tip),tipOuterEdgeMM=float(tipEdge)))
  tips.append(tip);cams.append(cam.describe());masks.append(m)
 travel=float(min(tips));rawstations=np.rint(ROW0-.5-STATION_FRACTIONS*travel/PIX).astype(int)
 stations=(ROW0-(rawstations+.5))*PIX
 rows=[];common=[]
 for i,(y,v) in enumerate(zip(rawstations,stations)):
  vv=[]
  for m in masks:
   q=np.flatnonzero(m[y])
   ok=len(q)>0 and np.all(np.diff(q)==1)
   vv.append([float((q.min()-N/2)*PIX),float((q.max()+1-N/2)*PIX)]if ok else None)
  rows.append(dict(requestedFraction=float(STATION_FRACTIONS[i]),imageRow=int(y),actualLongitudinalMM=float(v),perViewIntervalsMM=vv,sourceState='observed-interval'if all(x is not None for x in vv)else 'unknown-common'))
  if all(x is not None for x in vv):common.append(i)
 goodmask=all(x['sourcePixels']>=750 and x['boundsYX'][0]>=4 and x['boundsYX'][1]<N-4 and x['boundsYX'][2]>=4 and x['boundsYX'][3]<N-4 for x in summ)
 denseY=(ROW0-(np.arange(N)+.5))*PIX;domain=(denseY>=.10*travel)&(denseY<=.90*travel)
 ones=[np.sum(np.diff(np.pad(m.astype(np.int8),((0,0),(1,1))),axis=1)==1,axis=1)==1 for m in masks]
 densecommon=np.logical_and.reduce(ones)&domain
 gates={'existingExactNativeRootTopologyAndVisibleEligibility':bool(old['eligible']),'fourRealMasksNonclippedAnd>=750':bool(goodmask),'commonTravel>=30mmAndTipGauge<=2px':bool(travel>=30 and max(tips)-min(tips)<=2*PIX+1e-9),'atLeast15Of19CommonMeasuredRows':len(common)>=15,'denseSharedIntervalSupport>=85pctAnd32Rows':bool(densecommon.sum()>=32 and densecommon.sum()/max(1,domain.sum())>=.85),'uniqueMeasuredPixelRows':len(set(rawstations))==len(rawstations)}
 out={'sourceSHA256':sha(SOURCE/'Akane-PC1.1-author.fbx'),'sourceNativeKey':1975,'existingSourceQualSHA256':sha(PRIOR/'source-qualification.json'),'priorSourceNativeGeometrySHA256':old['sourceP_SHA'],'priorNativeFaceSHA256':old['sourceI_SHA'],'nativeV':71,'nativeT':133,'nativeRootRingCount':10,'rootAnchorP':c['rootP'].tolist(),'rootCenter':c['C'].tolist(),'rootFrameRows':c['L'].tolist(),'cameraGauge':cams,'trainMaskProof':summ,'commonTravelMM':travel,'tipSupportMM':[float(x['tipOuterEdgeMM'])for x in summ],'measuredPointTable':rows,'validCommonStationIndices':common,'denseSupport':{'rows':int(densecommon.sum()),'denominator':int(domain.sum()),'fraction':float(densecommon.sum()/max(1,domain.sum()))},'gates':gates,'eligible':all(gates.values()),'preregSHA256':lock,'heldAcquired':False,'fitSawNativeInterior':False,'inputScope':'Known ordered actual native root and four source-assisted isolated silhouette interval observations only. Actual raw hidden target P/I/host retained solely by source builder; no 3D point correspondence inferred from moving extrema.','elapsedSeconds':time.monotonic()-st,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 h=wr('observed-point-table.json',out);print('SOURCE',h,json.dumps(gates), 'common',len(common), 'travel',travel,flush=True)
 if not out['eligible']:sys.exit(3)
if __name__=='__main__':main()
