"""Actual source qualification only. No sweep estimator or candidate execution."""
from source import *
import time,resource,subprocess
def main():
 subprocess.run(['sha256sum','-c','acquisition.sha256'],cwd=D,check=True)
 st=time.monotonic();sel,meta=load();obs=D/'observations';obs.mkdir(exist_ok=False);rows={}
 for key in KEYS:
  c=extract(sel,key);P,I,rr,R,C,L,HP,HF=[c[k]for k in ('P','I','root','rootP','C','L','hostP','hostF')]
  area=np.linalg.norm(np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]),axis=1)/2
  counts=np.unique(c['layers'],return_counts=True)[1].tolist();shared=np.flatnonzero(c['ct']==2)
  wrong=sum(int(len(q)==2 and np.array_equal(q[0],q[1]))for k in shared for q in [c['raw'][c['iv']==k]])
  rootd=np.array([near(q,HP[HF])[0]*1000 for q in np.vstack([R,(R+np.roll(R,-1,axis=0))/2,C])])
  rooted=bool(rootd[:14].max()<=4 and np.median(rootd[:14])<=2 and rootd[:14].min()<=.5 and rootd[-1]<=7)
  nativeTopo=(len(P)==71 and len(I)==133 and counts==[7]*10+[1] and c['ct'].max()==2 and wrong==0 and area.min()>1e-12 and abs((R-C)@L[1]).max()<=1e-6)
  sources=[]; masks=[]; cams=[];edges=[];travel=[]
  for yaw in [0,90]:
   cam=root_cam(c,yaw);h,z=isolated(c,cam);m=h>=0;yy,xx=np.where(m);row0=N/2+.06*N/SPAN
   travel.append((row0-min(yy)-.5)*SPAN/N)
   border=(int(yy.min()),int(yy.max()),int(xx.min()),int(xx.max()))
   sources.append({'yaw':yaw,'pixels':int(m.sum()),'bounds_yx':list(border),'tipExtentMM':float(travel[-1]*1000),'maskSHA':ah(m)})
   masks.append(m);cams.append(cam.describe())
   Image.fromarray((m*255).astype(np.uint8)).save(obs/f'{key}-train-{yaw}-mask.png')
   Image.fromarray(clay(P,I,h,cam)).save(obs/f'{key}-train-{yaw}-clay.png')
  common=min(travel);yr=N/2+.06*N/SPAN-(np.arange(N)+.5);s=yr*SPAN/N
  rb=(s>=.10*common)&(s<=.90*common)
  def one(mask):return (np.sum(np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1)==1,axis=1)==1)
  ok=rb&one(masks[0])&one(masks[1])
  visible=[]
  for yaw in (0,45,90,180,-90,-45):
   cam=glob_cam(c,yaw);h,_,p,f=assembled(c,cam);m=(h>=0)&(h<len(I));visible.append({'yaw':yaw,'ownerPixels':int(m.sum())})
   if yaw in (0,90,-90):
    im=clay(p,f,h,cam);im[m]=(im[m].astype(float)*[.82,.92,1.04]).clip(0,255).astype(np.uint8);Image.fromarray(im).save(obs/f'{key}-qualified-{yaw}-assembled.png')
  goodmask=all(x['pixels']>=750 and x['bounds_yx'][0]>=4 and x['bounds_yx'][1]<N-4 and x['bounds_yx'][2]>=4 and x['bounds_yx'][3]<N-4 for x in sources)
  projection=bool(goodmask and common>=.03 and abs(travel[0]-travel[1])<=2*SPAN/N and ok.sum()>=32 and ok.sum()/max(1,rb.sum())>=.85)
  vs=sum(v['ownerPixels']>=100 for v in visible)>=2;qualified=bool(rooted and nativeTopo and projection and vs)
  # Only root P data, actual cameras and actual training masks are released to estimator, not native target coordinates.
  out={'key':key,'sourceP_SHA':ah(P),'sourceI_SHA':ah(I),'sourceTriangleRosterSHA':ah(c['sourceTri']),'sourceRootP_SHA':ah(R),'retainedHostP_SHA':ah(HP),'retainedHostI_SHA':ah(HF),'sourceRootVertices':7,'sourceV':len(P),'sourceT':len(I),'graphLayers':counts,'sourceNonmanifold':int((c['ct']>2).sum()),'sourceSameDirected':wrong,'sourceMinTriangleAreaMM2':float(area.min()*1e6),'sourceRootPlanarityMM':float(abs((R-C)@L[1]).max()*1000),'actualRootRingVertexDistancesMM':rootd[:7].tolist(),'actualRootEdgeMidpointDistancesMM':rootd[7:14].tolist(),'rootCenterDistanceMM':float(rootd[-1]),'rootDistances14MedianMM':float(np.median(rootd[:14])),'rootDistances14MaxMM':float(rootd[:14].max()),'sourceActualRootSupport':rooted,'sourceTopologyPass':bool(nativeTopo),'observations':sources,'actualCommonTravelMM':float(common*1000),'actualCommonSingleIntervalRows':int(ok.sum()),'actualCommonRows':int(rb.sum()),'actualCommonSingleIntervalFraction':float(ok.sum()/max(1,rb.sum())),'sourceProjectionPass':projection,'assembledActualVisibleRoster':visible,'assembledVisibilityPass':bool(vs),'eligible':qualified,'originalSkinJointRoster':c['skin'],'nativeAllWeightSumRange':c['weightSum']}
  rows[str(key)]=out
  if qualified:
   np.savez_compressed(obs/f'{key}-fit-input.npz',rootP=R,C=C,L=L,masks=np.stack(masks),cameraTarget=np.array([v['target_m']for v in cams]),cameraAxes=np.array([v['axes_right_up_back']for v in cams]),commonTravel=common)
   out['fitInputSHA']=hf(obs/f'{key}-fit-input.npz')
  print(key,'root',rooted,'support',out['rootDistances14MedianMM'],out['rootDistances14MaxMM'],'projection',projection,'mask pixels',[v['pixels'] for v in sources],'common',common,'rows',ok.sum(),rb.sum(),'visible',visible,'qualifies',qualified,flush=True)
 wr(D/'source-qualification.json',{'scope':'True source qualification; no candidate and no held target capture; original CC0 author known root, source-assisted isolation; no native interior coordinates released to fitter','sourceSHA':hf(SOURCE/'Akane-PC1.1-author.fbx'),'acquisitionLockSHA':hf(D/'acquisition.sha256'),'sourceAnimationInventory':meta,'sourceCohort':rows,'eligible':[int(k)for k,v in rows.items()if v['eligible']],'elapsedS':time.monotonic()-st,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 print('source qualification sealed')
if __name__=='__main__':main()
