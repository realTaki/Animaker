"""Source-only development state, calibrate competent binary threshold prospectively; no evaluation state rendered."""
from alpha_model import *
from datetime import datetime,timezone
m=Head();thresholds=(.001,.025,.05,.10,.15,.20,.25,.35,.50);scores={str(t):[]for t in thresholds};rows=[];pan=[]
for yaw in (0,45,-45):
 f0=m.fragments(m.P,yaw,384);n=composite_ref(f0)
 f=m.fragments(m.points(DEV,1),yaw,384);ref=composite_ref(f);b=composite_fast(f);assert np.array_equal(b,ref)
 assert np.array_equal(composite_fast(f0),n)
 for t in thresholds:scores[str(t)].append(loss(ref,composite_fast(f,t),n))
 rows.append({'yaw':yaw,'neutral':f0['stats'],'development':f['stats'],'observedChangedPixels':int(roi(ref,n)[0].sum()),'referenceFastByteExact':True})
 pan.append((yaw,ref,n,f))
avg={k:float(np.mean(v))for k,v in scores.items()};t=float(min(avg,key=avg.get));panels=[]
for yaw,ref,n,f in pan:
 a=composite_fast(f,t);support=np.zeros_like(n);support[:]=240
 support.reshape(-1,3)[f['at']]=[195,65,128]
 panels.append((f'{DEV} {yaw:+d}°: binary t={t}; full active layer support', [n,ref,a,support]))
rec={'sourceNativeFBXSHA':m.FBXSHA,'sourceNativeAtlasSHA':m.atlasSHA,'sourceNeutralCenterM':m.center.tolist(),'sourceNeutralSpanM':m.span,'sourceDevNativeAuthorEndpoint':DEV,'sourceCutoffMinAlpha':CUT,'actualFixedCandidateThresholdRoster':thresholds,'actualDevelopmentScores':scores,'actualMeanScore':avg,'selectedBinaryThreshold':t,'sourceRows':rows,'sourceOnlyCandidateFitRun':False,'sourceOnlyEvaluationTargetRendered':False,'claim':'Source-only actual original author dev neutral and cheek endpoint; sRGB-linear source alpha compositing reference and vector candidate byte equality, no engine parity.'}
rec['actualBoardSHA']=board(panels,['neutral','actual composited source','best dev binary','active front alpha support'],'Development source only: alpha-layer ordering and binary calibration',D/'actual-dev-calibration-board.jpg')
save_json(D/'dev-calibration.json',rec);print(json.dumps(rec,indent=2));print(sha(D/'dev-calibration.json'))
