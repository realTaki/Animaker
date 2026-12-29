"""Read sealed estimator products, reveal private truth once, evaluate actual held images and physical states."""
from perspective_model import *
from base.qa.strict_crossing_gate import exact
m=Head();start=time.perf_counter();fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text())
assert fr['protocolSHA']==sha(D/'protocol.md') and fr['observationLockSHA']==sha(D/'observations/observation-lock.json') and ob['privateTargetLockSHA']==sha(D/'truth-private/targets.json')
truth=json.loads((D/'truth-private/targets.json').read_text());assert not(D/'results/evaluation.json').exists()
H=D/'results/held';H.mkdir(exist_ok=True)
def norms(a,b):
 e=np.linalg.norm(a-b,axis=1)*1000;return {'RMSMM':float(np.sqrt(np.mean(e*e))),'P95MM':float(np.percentile(e,95)),'maxMM':float(e.max()),'N':len(e)}
def physical(p):
 f=m.F;tt=p[f];bad=set(np.flatnonzero(np.linalg.norm(np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]),axis=1)<1e-12).tolist());pairs=set(map(tuple,exact(p,f,np.ones(len(f),bool)).tolist()))
 return pairs,bad
def fit_feature(arm,key,x):
 w,r,d=m.params(arm,x);return np.concatenate([features(m.rgb(m.points(key,w),y,r,d))for y in TRAIN])
def rankdiag(arm,z):
 x=np.array(z['normalizedX']);cols=[]
 for j in range(len(x)):
  a=x.copy();b=x.copy();a[j]=max(0.,a[j]-.01);b[j]=min(1.,b[j]+.01);cols.append((fit_feature(arm,z['family'],b)-fit_feature(arm,z['family'],a))/(b[j]-a[j]))
 M=np.array(cols).T;s=np.linalg.svd(M,compute_uv=False);rank=int(np.sum(s>=s[0]*.01))if s[0]>0 else 0
 near=[(k,t['x'])for k,f in z['familySearch'].items()for t in f['log']if t['loss']<=z['loss']+.01];unique={(k,tuple(x))for k,x in near};A=np.array([x for k,x in unique]);r=.85+.33*A[:,1];rho=A[:,2]if arm=='B'else np.zeros(len(A))
 return {'observedFeatureJacobianSingularValues':s.tolist(),'sampledRank':rank,'columns':len(x),'condition':float(s[0]/s[-1])if s[-1]>0 else None,'nearOptimalSampleCountUnique':len(unique),'nearOptimalFamilies':sorted({k for k,x in unique}),'nearOptimalStrengthRange':[float(A[:,0].min()),float(A[:,0].max())],'nearOptimalRatioRange':[float(r.min()),float(r.max())],'nearOptimalRhoRange':[float(rho.min()),float(rho.max())]}
def score(s,t,depth=False):
 a,b=masks(s['rgb']);c,d=masks(t['rgb']);co=s['actual_mask']&t['actual_mask']
 z={'silhouetteIoU':iou(a,c),'redIoU':iou(b,d),'sourceRGBForegroundPixels':int(a.sum()),'sourceRGBRedPixels':int(b.sum()),'candidateRGBForegroundPixels':int(c.sum()),'candidateRGBRedPixels':int(d.sum())}
 if depth:z['commonTrueCameraDepthMAEMM']=float(abs(s['depth'][co]-t['depth'][co]).mean()*1000);z['commonActualDepthPixels']=int(co.sum())
 return z
def mean(rows,k):return float(np.mean([x[k]for x in rows]))
rows={};trainrows=[];heldrows=[]
for cid,c in fr['cases'].items():
 if not c['qualified']:continue
 t=truth[cid];fp=D/f'truth-private/{cid}-P.npy';assert sha(fp)==t['targetPSHA'];P=np.load(fp);assert np.array_equal(P,m.points(t['authorKey'],1))
 p={};r={'actualSourceTruth':t,'arms':{},'held':{},'actualNativeStress':{}}
 for arm,z in c['arms'].items():
  f=D/f'results/{cid}-{arm}-P.npy';assert sha(f)==z['actualCandidatePSHA'];q=np.load(f);assert np.array_equal(q,m.points(z['family'],z['strength']));p[arm]=q
  d=z['distanceM'];rr=z['ratio'];x={'family':z['family'],'actualFamilyCorrect':z['family']==t['authorKey'],'strength':z['strength'],'actualStrengthError':abs(z['strength']-1),'ratio':rr,'relativeRatioError':abs(rr/t['ratio']-1),'distanceM':d,'relativeDistanceError':abs(d/t['distanceM']-1)if d is not None else None,
  'impliedCropFactor':d/(.56*rr)if d is not None else None,'sourceTrueCropFactor':t['distanceM']/(.56*t['ratio']),'nativeActiveUnion':norms(q[m.active],P[m.active]),'nativeAllP':norms(q,P),'nonSupportExactP':bool(np.array_equal(q[~m.exact_support],P[~m.exact_support])),'trainLoss':z['loss'],'actualUniqueRenderProposals':z['uniqueRenderProposals'],'actualRequestedProposals':z['requestedProposals'],'fitSeconds':z['actualFitWallSeconds'],'observability':rankdiag(arm,z)}
  r['arms'][arm]=x
 for y in TRAIN:
  f=D/f'observations/{cid}-{y:+d}.png';src=np.asarray(Image.open(f).convert('RGB'));assert np.array_equal(src,m.rgb(P,y,t['ratio'],t['distanceM']))
  ss=[src];pred={}
  for arm,z in c['arms'].items():
   q=m.rgb(p[arm],y,z['ratio'],z['distanceM']);ss.append(q)
   pred[arm]=[iou(a,b)for a,b in zip(masks(src),masks(q))]
  trainrows.append((f'{t["authorKey"]} / {y:+d} deg; A,B red IoU {pred["A"][1]:.3f}, {pred["B"][1]:.3f}',ss))
 for y in HELD:
  src=m.rgb(P,y,t['ratio'],t['distanceM'],384,True);sha_s=save_rgb(H/f'{cid}-truth-{y:+d}.png',src['rgb']);vr={'actualSourceRGBSHA':sha_s,'arms':{}}
  panels=[src['rgb']]
  for arm,z in c['arms'].items():
   joint=m.rgb(p[arm],y,z['ratio'],z['distanceM'],384,True)
   truecam=m.rgb(p[arm],y,t['ratio'],t['distanceM'],384,True)
   a=save_rgb(H/f'{cid}-{arm}-joint-{y:+d}.png',joint['rgb']);b=save_rgb(H/f'{cid}-{arm}-shape-{y:+d}.png',truecam['rgb'])
   vr['arms'][arm]={'joint':score(src,joint),'shapeOnly':score(src,truecam,True),'jointRGBSHA':a,'shapeOnlyRGBSHA':b}
   panels.extend([joint['rgb'],truecam['rgb']])
  heldrows.append((f'{t["authorKey"]} {y:+d} deg (actual held)',panels));r['held'][str(y)]=vr
 for state,delta in [('identity',np.zeros_like(P)),('nativeBlink',m.G['shapes']['blink']),('nativeMouthA',m.G['shapes']['A'])]:
  pairs,bad=physical(P+delta);k={'sourceStrictPairs':len(pairs),'sourceDegenerates':len(bad),'arms':{}}
  for arm in 'AB':
   pa,ba=physical(p[arm]+delta);k['arms'][arm]={'strictPairs':len(pa),'newStrictPairIDs':sorted(pa-pairs),'removedStrictPairs':len(pairs-pa),'degenerates':len(ba),'newDegenerateIDs':sorted(ba-bad)}
  r['actualNativeStress'][state]=k
 for arm,z in r['arms'].items():
  for typ in ('joint','shapeOnly'):
   for k in ('silhouetteIoU','redIoU')+(('commonTrueCameraDepthMAEMM',)if typ=='shapeOnly'else ()):
    z[f'heldMean_{typ}_{k}']=mean([v['arms'][arm][typ]for v in r['held'].values()],k)
  z['novelStrictPairOccurrences']=sum(len(v['arms'][arm]['newStrictPairIDs'])for v in r['actualNativeStress'].values())
  z['novelDegenerateOccurrences']=sum(len(v['arms'][arm]['newDegenerateIDs'])for v in r['actualNativeStress'].values())
  z['commonGates']={'familyAndStrength':z['actualFamilyCorrect']and z['actualStrengthError']<=.05,'activeRMS':z['nativeActiveUnion']['RMSMM']<=.5,'jointHeld':z['heldMean_joint_silhouetteIoU']>=.98 and z['heldMean_joint_redIoU']>=.90,'shapeOnlyHeld':z['heldMean_shapeOnly_silhouetteIoU']>=.98 and z['heldMean_shapeOnly_redIoU']>=.90,'physical':z['novelStrictPairOccurrences']==0 and z['novelDegenerateOccurrences']==0,'outsideExact':z['nonSupportExactP']}
  z['cameraGate']=z['relativeDistanceError']<=.15 and z['relativeRatioError']<=.02 if arm=='B'and z['relativeDistanceError']is not None else (False if arm=='B'else None)
  z['pass']=all(z['commonGates'].values())and(z['cameraGate']if arm=='B'else True)
 rows[cid]=r;print(cid,t['authorKey'],{a:{'family':z['family'],'parameters':[z['strength'],z['ratio'],z['distanceM']],'RMS':z['nativeActiveUnion']['RMSMM'],'joint':(z['heldMean_joint_silhouetteIoU'],z['heldMean_joint_redIoU']),'shape':(z['heldMean_shapeOnly_silhouetteIoU'],z['heldMean_shapeOnly_redIoU']),'novel':z['novelStrictPairOccurrences'],'gates':z['commonGates'],'camera':z['cameraGate']}for a,z in r['arms'].items()},flush=True)
agg={}
for arm in 'AB':
 zs=[r['arms'][arm]for r in rows.values()];agg[arm]={'passingCases':sum(x['pass']for x in zs),'cases':len(zs),'actualActiveMeanRMSMM':mean([x['nativeActiveUnion']for x in zs],'RMSMM'),'novelStrictPairOccurrences':sum(x['novelStrictPairOccurrences']for x in zs),'novelDegenerateOccurrences':sum(x['novelDegenerateOccurrences']for x in zs)}
 for k in ('heldMean_joint_silhouetteIoU','heldMean_joint_redIoU','heldMean_shapeOnly_silhouetteIoU','heldMean_shapeOnly_redIoU','heldMean_shapeOnly_commonTrueCameraDepthMAEMM','relativeRatioError','fitSeconds'):
  agg[arm][k]=mean(zs,k)
A,B=agg['A'],agg['B'];x=A['actualActiveMeanRMSMM'];gates={'meanActiveShapeGain':B['actualActiveMeanRMSMM']<=(.8*x if x>.1 else x+.05),'jointHeldSilhouetteNoninferior':B['heldMean_joint_silhouetteIoU']>=A['heldMean_joint_silhouetteIoU']-.005,'jointHeldRedNoninferior':B['heldMean_joint_redIoU']>=A['heldMean_joint_redIoU']-.02,'noGreaterNovelPairs':B['novelStrictPairOccurrences']<=A['novelStrictPairOccurrences'],'BAbsoluteAllQualified':B['passingCases']==B['cases']}
board_hash={}
board_hash['train']=board(trainrows,'Actual native two-view train | parallel vs perspective',['source RGB','A parallel fit','B perspective fit'],D/'actual-train-board.jpg')
board_hash['held']=board([x for i,x in enumerate(heldrows)if i%5 in(0,2,4)],'Actual new held | joint-camera vs calibrated shape',['source RGB','A joint','A true camera','B joint','B true camera'],D/'actual-held-board.jpg',cell=184)
o={'protocolSHA':sha(D/'protocol.md'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'sourceTargetLockSHA':sha(D/'truth-private/targets.json'),'actualSelectedTriangles':len(m.F),'actualActiveUnionCount':int(m.active.sum()),'actualExactSupportCount':int(m.exact_support.sum()),'actualCases':rows,'aggregate':agg,'relativeGates':gates,'actualEvaluationSeconds':time.perf_counter()-start,'actualBoardSHA':board_hash,'scope':'Camera diagnostic on actual same-source three native author shape endpoints, exact rendered ordinary RGB. No photographic/AI capture, other identity, arbitrary shape, shader/engine or art claim.'}
save_json(D/'results/evaluation.json',o);print('FINAL',sha(D/'results/evaluation.json'),json.dumps(agg,indent=2),gates,flush=True)
