"""One postfreeze true native evaluator. Physical source-relative witness and new actual held appearances."""
from alpha_model import *
import time
m=Head();start=time.perf_counter();fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text());truth=json.loads((D/'truth-private/target-lock.json').read_text())
assert fr['protocolSHA']==sha(D/'protocol.md')==ob['protocolSHA'] and fr['actualObservationLockSHA']==sha(D/'observations/observation-lock.json')and ob['sourceActualPrivateTargetLockSHA']==sha(D/'truth-private/target-lock.json')and fr['actualDevCalibrationSHA']==sha(D/'binary-calibration.json')
assert not(D/'results/evaluation.json').exists()
Acal=json.loads((D/'binary-calibration.json').read_text());th=Acal['selectedThreshold'];al=Acal['selectedConstantOpacity']
def qualify(f,ref,n,mincue):
 q=roi(ref,n)[0];ma=np.max(abs(ref.astype(np.int16)-f['base'].astype(np.int16)),axis=2)>=4
 yy,xx=np.nonzero(np.any(ref!=240,axis=2));dim=ref.shape[0];st=f['stats'];ok=len(xx)>0 and min(xx.min(),yy.min())>=2 and max(xx.max(),yy.max())<=dim-3
 good=ma.sum()>=mincue and q.sum()>=mincue and st['actualPartialAlphaFragments']>=mincue and st['actualDistinctComponentDepthTieCount']==0 and st['actualMaximumLayerCount']<=8 and ok
 return {'sourceActualMaterialCuePixels':int(ma.sum()),'sourceActualRGBChangePixels':int(q.sum()),'sourceActualLayerStats':st,'actualCropSupport':bool(ok),'sourceQualified':bool(good)}
def norm(a,b):
 e=np.linalg.norm(a-b,axis=1)*1000;return {'N':len(e),'RMSMM':float(np.sqrt(np.mean(e*e))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}
def score(ref,pred,n):
 a,head=roi(ref,n);b,_=roi(pred,n);u=a|b
 q=np.abs(ref.astype(float)-pred.astype(float))/255.
 return {'normalizedROILoss':loss(ref,pred,n),'sourceCuePixels':int(a.sum()),'predictedCuePixels':int(b.sum()),'RGBChangeIoU':float((a&b).sum()/u.sum())if u.any()else None,'observedCueMAE255':float(q[a].mean()*255)if a.any()else None,'headMAE255':float(q[head].mean()*255)if head.any()else None,'actualByteExactRGB':bool(np.array_equal(ref,pred))}
selected=np.any(m.exact_support[m.I],axis=1)
def physical(P):
 # fixed selected affected triangles vs all actual native Body; exact canonical source self/cross incidence.
 f=m.I;v=P[f];bad=set(np.flatnonzero(np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)<1e-12).tolist());pairs=set(map(tuple,exact(P,f,selected).tolist()))
 return pairs,bad
H=D/'results/held';H.mkdir(exist_ok=True)
trainpan=[];heldpan=[];res={}
for cid,c in fr['cases'].items():
 t=truth[cid]
 if not c['qualified']:
  # No candidate or held for unqualified source. Show actual training ordinary RGB and observed cue only.
  for y in TRAIN:
   src=np.asarray(Image.open(D/f'observations/{cid}-{y:+d}.png').convert('RGB'));n=np.asarray(Image.open(D/f'observations/neutral-{y:+d}.png').convert('RGB'));ch=roi(src,n)[0];s=src.copy();s[ch]=[200,60,125]
   trainpan.append((f'{t["sourceActualAuthorKey"]} {y:+d}°  SOURCE ABSTAIN: {ch.sum()} cue px',[src,n,s,n,n]))
  res[cid]={'sourceQualified':False,'actualPrivateAuthorTargetReceipt':t,'notFittedOrHeld':True};continue
 F=D/f'truth-private/{cid}-P.npy';assert sha(F)==t['sourceActualTargetPSHA'];P=np.load(F);assert np.array_equal(P,m.points(t['sourceActualAuthorKey'],1.));moved=np.linalg.norm(P-m.P,axis=1)>1e-7
 row={'sourceQualified':True,'actualSourceTruth':t,'arms':{},'held':{},'nativeStress':{},'train':{}};pred={}
 for arm,z in c['arms'].items():
  f=D/f'results/{cid}-{arm}-P.npy';assert sha(f)==z['actualFrozenCandidatePSHA'];q=np.load(f);k=z['selected']['key'];w=z['selected']['weight'];assert np.array_equal(q,m.points(k,w));pred[arm]=q
  row['arms'][arm]={'family':k,'strength':w,'nativeFamilyCorrect':k==t['sourceActualAuthorKey'],'strengthAbsError':abs(1.-w),'actualTrainLoss':z['selected']['loss'],'nativeMovedTrue':norm(q[moved],P[moved]),'nativeUnionActive':norm(q[m.active],P[m.active]),'nativeWholeBody':norm(q,P),'outsideDictionarySupportExact':bool(np.array_equal(q[~m.exact_support],P[~m.exact_support])),'candidateEqualLossCount':z['equalBestCount'],'candidateNearCount':z['sampledNearCount'],'candidateNearFamilies':z['sampledNearFamilies'],'candidateNearWeightRange':z['sampledNearWeights']}
 for y in TRAIN:
  f=m.fragments(P,y,256);ref=composite_ref(f);src=np.asarray(Image.open(D/f'observations/{cid}-{y:+d}.png').convert('RGB'));assert np.array_equal(src,ref);assert np.array_equal(ref,composite_fast(f))
  n=np.asarray(Image.open(D/f'observations/neutral-{y:+d}.png').convert('RGB'));pics=[src];vr={}
  for arm in 'AB':
   ff=m.fragments(pred[arm],y,256);joint=composite_fast(ff,th,al)if arm=='A'else composite_fast(ff);geo=composite_fast(ff)
   vr[arm]={'ownMaterial':score(src,joint,n),'trueMaterial':score(src,geo,n)};pics.extend([joint,geo])
  trainpan.append((f'{t["sourceActualAuthorKey"]} {y:+d}° actual train',[*pics]));row['train'][str(y)]=vr
 # Actual new held cameras, same source scalar acquisition independent compositor.
 for y in HELD:
  n=composite_ref(m.fragments(m.P,y,384));f=m.fragments(P,y,384);ref=composite_ref(f);assert np.array_equal(ref,composite_fast(f));qu=qualify(f,ref,n,50);r={'actualSourceQualification':qu,'actualSourceRGBSHA':save_rgb(H/f'{cid}-source-{y:+d}.png',ref),'arms':{}};pics=[ref]
  for arm in 'AB':
   ff=m.fragments(pred[arm],y,384);joint=composite_fast(ff,th,al)if arm=='A'else composite_fast(ff);geo=composite_fast(ff);assert np.array_equal(geo,composite_ref(ff))
   r['arms'][arm]={'joint':score(ref,joint,n),'trueMaterial':score(ref,geo,n),'actualJointRGBSHA':save_rgb(H/f'{cid}-{arm}-joint-{y:+d}.png',joint),'actualTrueMaterialRGBSHA':save_rgb(H/f'{cid}-{arm}-true-{y:+d}.png',geo),'candidateLayerStats':ff['stats']}
   pics.extend([joint,geo])
  row['held'][str(y)]=r;heldpan.append((f'{t["sourceActualAuthorKey"]} {y:+d}° actual new held {"eligible"if qu["sourceQualified"]else "ABSTAIN"}',pics))
 # Physical true shared source selected-vs-all. Cache only exact equal array, not close P.
 for state,d in [('nativeIdentity',np.zeros_like(P)),('nativeVRCBlink',m.g['shapes']['vrc_blink']),('nativeVRCAA',m.g['shapes']['vrc_aa'])]:
  tP=P+d;src_pair,src_bad=physical(tP);v={'actualSourceStrictPairs':len(src_pair),'actualSourceDegenerates':len(src_bad),'arms':{}}
  for arm,p in pred.items():
   q=p+d;pa,ba=(src_pair,src_bad)if np.array_equal(q,tP)else physical(q)
   v['arms'][arm]={'actualPairs':len(pa),'newPairIDs':sorted(pa-src_pair),'removedPairCount':len(src_pair-pa),'actualDegenerates':len(ba),'newDegenerateIDs':sorted(ba-src_bad),'nonDictRowsExact':bool(np.array_equal(q[~m.exact_support],tP[~m.exact_support]))}
  row['nativeStress'][state]=v
 ys=[int(y)for y,v in row['held'].items()if v['actualSourceQualification']['sourceQualified']]
 heldEligible=len(ys)>=3 and min(ys,default=0)<0<max(ys,default=0)
 for arm,z in row['arms'].items():
  for typ in ('joint','trueMaterial'):
   for met in ('normalizedROILoss','RGBChangeIoU','observedCueMAE255','headMAE255'):
    vv=[r['arms'][arm][typ][met]for y,r in row['held'].items()if r['actualSourceQualification']['sourceQualified']]
    z['heldMean_'+typ+'_'+met]=float(np.mean(vv))if vv and all(u is not None for u in vv)else None
  z['actualHeldQualifiedYaws']=ys;z['actualHeldQualified']=heldEligible
  z['newStrictPairOccurrences']=sum(len(v['arms'][arm]['newPairIDs'])for v in row['nativeStress'].values());z['newDegenerateOccurrences']=sum(len(v['arms'][arm]['newDegenerateIDs'])for v in row['nativeStress'].values())
  z['gates']={'familyStrength':z['nativeFamilyCorrect']and z['strengthAbsError']<=.05,'nativeGeometry':z['nativeMovedTrue']['RMSMM']<=1 and z['nativeUnionActive']['RMSMM']<=.5,'sourceHeldQualification':heldEligible,'trueMaterialHeld':heldEligible and z['heldMean_trueMaterial_normalizedROILoss']<=.01 and z['heldMean_trueMaterial_RGBChangeIoU']>=.90,'jointHeld':heldEligible and z['heldMean_joint_normalizedROILoss']<=.015 and z['heldMean_joint_RGBChangeIoU']>=.85,'sourceRelativePhysical':z['newStrictPairOccurrences']==0 and z['newDegenerateOccurrences']==0,'outsideExact':z['outsideDictionarySupportExact']and all(v['arms'][arm]['nonDictRowsExact']for v in row['nativeStress'].values())};z['pass']=all(z['gates'].values())
 res[cid]=row;print(cid,t['sourceActualAuthorKey'],{a:{'family':z['family'],'strength':z['strength'],'trainLoss':z['actualTrainLoss'],'movedRMSMM':z['nativeMovedTrue']['RMSMM'],'jointLoss':z['heldMean_joint_normalizedROILoss'],'jointCueIoU':z['heldMean_joint_RGBChangeIoU'],'trueMaterialLoss':z['heldMean_trueMaterial_normalizedROILoss'],'newStrict':z['newStrictPairOccurrences'],'newDeg':z['newDegenerateOccurrences'],'gates':z['gates']}for a,z in row['arms'].items()},flush=True)
agg={}
for arm in 'AB':
 rs=[v['arms'][arm]for v in res.values()if v['sourceQualified']]
 z={'eligibleCases':len(rs),'actualPassingCases':sum(v['pass']for v in rs),'actualMeanMovedRMSMM':float(np.mean([r['nativeMovedTrue']['RMSMM']for r in rs])),'actualMeanUnionRMSMM':float(np.mean([r['nativeUnionActive']['RMSMM']for r in rs])),'actualNewStrictPairOccurrences':sum(r['newStrictPairOccurrences']for r in rs),'actualNewDegenerateOccurrences':sum(r['newDegenerateOccurrences']for r in rs)}
 for k in ('heldMean_joint_normalizedROILoss','heldMean_joint_RGBChangeIoU','heldMean_trueMaterial_normalizedROILoss','heldMean_trueMaterial_RGBChangeIoU'):
  vv=[r[k]for r in rs if r[k]is not None];z[k]=float(np.mean(vv))if len(vv)==len(rs)else None
 agg[arm]=z
A,B=agg['A'],agg['B'];va=A['actualMeanMovedRMSMM'];la=A['heldMean_joint_normalizedROILoss'];g={'movedRMSBenefitOrNoninferior':B['actualMeanMovedRMSMM']<=(.8*va if va>.1 else va+.05),'jointLossBenefitOrNoninferior':None if la is None or B['heldMean_joint_normalizedROILoss']is None else B['heldMean_joint_normalizedROILoss']<=(.8*la if la>.005 else la+.002),'jointChangeIoUNoninferior':None if A['heldMean_joint_RGBChangeIoU']is None or B['heldMean_joint_RGBChangeIoU']is None else B['heldMean_joint_RGBChangeIoU']>=A['heldMean_joint_RGBChangeIoU']-.02,'trueMaterialNoninferior':None if A['heldMean_trueMaterial_normalizedROILoss']is None or B['heldMean_trueMaterial_normalizedROILoss']is None else B['heldMean_trueMaterial_normalizedROILoss']<=A['heldMean_trueMaterial_normalizedROILoss']+.002,'noMoreNewPhysical':B['actualNewStrictPairOccurrences']<=A['actualNewStrictPairOccurrences'] and B['actualNewDegenerateOccurrences']<=A['actualNewDegenerateOccurrences'],'BAbsoluteAllEligible':B['actualPassingCases']==B['eligibleCases']}
headers=['actual source','A joint','A true opacity','B joint','B true opacity'];hashes={'train':board(trainpan,headers,'Actual native RGB train, failed source qualification labelled',D/'actual-trained-board.jpg',cell=200),'held':board([q for i,q in enumerate(heldpan)if i%5 in (0,2,4)],headers,'Actual independent held cameras | quantized vs original source alpha',D/'actual-held-board.jpg',cell=200)}
out={'protocolSHA':sha(D/'protocol.md'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualPrivateTargetLockSHA':sha(D/'truth-private/target-lock.json'),'actualActiveNativeUnionVertices':int(m.active.sum()),'actualExactNativeSupportVertices':int(m.exact_support.sum()),'actualSelectedPhysicalFaces':int(selected.sum()),'allActualBodyTriangles':len(m.I),'actualCases':res,'aggregate':agg,'relativeGates':g,'actualEvaluationSeconds':time.perf_counter()-start,'actualBoardSHA':hashes,'claim':'actual authored option retrieval from exact ordinary source-compatible source RGB on two qualified states; known native dictionary, candidate forward differs only quantized support/opacity vs continuous original alpha, no independent game engine or arbitrary character.'}
save_json(D/'results/evaluation.json',out);print('FINAL',sha(D/'results/evaluation.json'),json.dumps(agg,indent=2),g,flush=True)
