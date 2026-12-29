"""Anonymous actual ordinary source RGB only, blind joint sign/side adjudication; no true target lock access."""
from model import *
m=Native();ob=json.loads((D/'observations/observation-lock.json').read_text());assert ob['protocolSHA']==sha(D/'protocol.md');assert not(D/'results/candidate-freeze.json').exists()
if not ob['minimumSourceGatePass']:raise SystemExit('source qualification STOP; no bank or held')
def read(z,typ):
 f=D/'observations'/z[typ+'RGBFile'];assert sha(f)==z[typ+'RGBSHA'];return np.asarray(Image.open(f).convert('RGB'))
start=time.perf_counter();cache={};heads={};res={}
mags=sorted({c['absoluteYawMagnitude']for c in ob['cases'].values()if c['localQualified']})
for mag in mags:
 for y in(-mag,mag):
  heads[y]=pin(m.render(m.head,y,'head'))
  for side in(-1,1):cache[(side,y)]=m.render(m.leg(m.candidate_ring(side)),y,'leg')
for cid,c in ob['cases'].items():
 if not c['localQualified']:res[cid]={'localQualified':False};continue
 leg=read(c,'leg');head=read(c,'head');q=pin(head);bd=int((q&~binary_erosion(q,np.ones((3,3),bool))).sum());assert not c['anchorQualified']or q.sum()>=20
 rr=[];mag=c['absoluteYawMagnitude']
 for y in(-mag,mag):
  for side in(-1,1):
   z=local_score(leg,cache[(side,y)]);j=iou(q,heads[y]);v=xor(q,heads[y]);rr.append({'side':side,'signedYaw':y,**z,'actualAnchorIoU':j,'actualAnchorXORPixels':v,'lossA':z['localLoss'],'lossB':z['localLoss']+.5*(1-j)if c['anchorQualified']else z['localLoss']})
 low=min(z['localLoss']for z in rr);nearA=[z for z in rr if z['localLoss']<=low+.01];nearB=[z for z in nearA if z['actualAnchorXORPixels']<=bd]if c['anchorQualified']else nearA
 def decide(arm):
  low=min(z['loss'+arm]for z in rr);eq=[z for z in rr if abs(z['loss'+arm]-low)<=1e-12];side={z['side']for z in eq};yaw={z['signedYaw']for z in eq};sc=sorted(z['loss'+arm]for z in rr)
  return {'bestLoss':low,'runnerUpMargin':sc[1]-sc[0],'exactTieHypotheses':[[z['side'],z['signedYaw']]for z in eq],'decidedSide':next(iter(side))if len(side)==1 else None,'decidedSignedYaw':next(iter(yaw))if len(yaw)==1 else None}
 r={'localQualified':True,'anchorQualified':c['anchorQualified'],'BAnchorFallback':not c['anchorQualified'],'actualAnchorBoundaryPixels':bd,'actualScoredHypotheses':rr,'arms':{'A':decide('A'),'B':decide('B')}}
 for arm,near in [('A',nearA),('B',nearB)]:
  z=r['arms'][arm];z['actualNearHypotheses']=[[u['side'],u['signedYaw']]for u in near];z['actualNearCount']=len(near);z['actualNearSideAmbiguous']=len({v['side']for v in near})>1;z['actualNearYawAmbiguous']=len({v['signedYaw']for v in near})>1;z['actualNearInconsistent']=not near
  if z['decidedSide']is not None:
   f=D/f'results/{cid}-{arm}-ring-P.npy';np.save(f,m.candidate_ring(z['decidedSide'])[0]);z['actualFrozenRingPSHA']=sha(f)
 print(cid,c['anchorQualified'],{a:{'side/yaw':[z['decidedSide'],z['decidedSignedYaw']],'margin':z['runnerUpMargin'],'near':z['actualNearHypotheses']}for a,z in r['arms'].items()},flush=True)
 res[cid]=r
save_json(D/'results/candidate-freeze.json',{'protocolSHA':sha(D/'protocol.md'),'observationLockSHA':sha(D/'observations/observation-lock.json'),'actualSourceNativeFBXSHA':m.FBXSHA,'sourceNativeAtlasSHA':m.texSHA,'actualCandidateRequestsPerLocalCaseArm':4,'actualSharedLocalRenders':len(cache),'actualSharedHeadRenders':len(heads),'actualFitWallSeconds':time.perf_counter()-start,'cases':res})
print('FREEZE',sha(D/'results/candidate-freeze.json'))
