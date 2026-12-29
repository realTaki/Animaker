"""After fit freeze only: known source true gaze and new actual held RGB/optical visibility.
Original physical source-relative stress, no further inference or held tuning.
"""
from gaze_model import *
from base.qa.strict_crossing_gate import exact,cross_exact
from PIL import ImageDraw,ImageFont
import time
T0=time.perf_counter()
m=Gaze();fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text());nr=json.loads((D/'results/neutral-observation-lock.json').read_text())['actualNeutralRows']
assert fr['protocolSHA']==sha(D/'protocol.md')and fr['observationLockSHA']==sha(D/'observations/observation-lock.json')and ob['privateAuthorTargetLockSHA']==sha(D/'truth-private/author-target.json')
truth=json.loads((D/'truth-private/author-target.json').read_text())
H=D/'results/held';H.mkdir(exist_ok=True)
def write_actual(fn,im):
    if fn.exists():
        import io
        z=io.BytesIO();Image.fromarray(im).save(z,format='PNG');assert z.getvalue()==fn.read_bytes()
    else:Image.fromarray(im).save(fn)
    return sha(fn)
def norm(q,p):
    e=np.linalg.norm(q-p,axis=1)*1000
    return {'N':len(e),'RMSMM':float(np.sqrt(np.mean(e*e))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}
def ov(a,b):
    u=a|b;return float((a&b).sum()/u.sum()) if u.any()else None
def held_score(a,b):
    x,y=a['visibleOptics'],b['visibleOptics'];com=x&y
    return {'actualVisibleRedCueIoU':ov(cue(a['rgb']),cue(b['rgb'])),'actualVisibleOpticalIoU':ov(x,y),'actualCommonVisibleOpticalDepthMAEMM':float(abs(a['dep'][com]-b['dep'][com]).mean()*1000)if com.any()else None,
            'actualSourceOpticalPixels':int(x.sum()),'actualCandidateOpticalPixels':int(y.sum()),'actualCommonVisibilityPixels':int(com.sum()),'actualSourceRedCuePixels':int(cue(a['rgb']).sum()),'actualCandidateRedCuePixels':int(cue(b['rgb']).sum()),'sourceWinnerAlphaUnder128':a['winnerAlphaUnder128'],'candidateWinnerAlphaUnder128':b['winnerAlphaUnder128']}
def pairself(p,f):return set(map(tuple,exact(p,f,np.ones(len(f),bool)).tolist()))
def paircross(p,a,b):return set(map(tuple,cross_exact(p,a,p,b).tolist()))
def deg(p,f):
    a=p[f];return set(np.flatnonzero(np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)<1e-12).tolist())
def physical(p):
    a,b=m.eyeF;h=m.hostF
    return {'eyePositiveSelf':pairself(p,a),'eyeNegativeSelf':pairself(p,b),'positiveEyeVsSkinLid':paircross(p,a,h),'negativeEyeVsSkinLid':paircross(p,b,h),'eyeEye':paircross(p,a,b)},[deg(p,a),deg(p,b)]
def record(z,t):return {k:{'actualPairs':len(z[k]),'newVsTrueSourcePairIDs':sorted(z[k]-t[k]),'removedCount':len(t[k]-z[k])}for k in z}
def overlay(a,mask,color=(25,134,239)):
    q=a.copy();q[mask]=color;return q
def whole_foreground(rgb):return np.any(rgb!=240,axis=2)
def outline(im,mask,color):
    q=im.copy();edge=mask&~cv2.erode(mask.astype('u1'),np.ones((3,3),np.uint8)).astype(bool);q[edge]=color;return q
rows=[];obsboard=[];fitboard=[];heldboard=[]
for c in fr['actualCases']:
    case=c['case'];t=truth[case];v0=ob['actualCases'][case]
    # Board of actual TRAIN observations including genuine source abstention. No held/evaluation for refused case.
    for y in TRAIN:
        im=np.asarray(Image.open(D/f'observations/{case}-{y:+d}.png'));roi=roi_for(nr[str(y)]['roi']);mask=cue(im)&roi
        pic=overlay(im,mask);x=int(round(nr[str(y)]['roi']['sourceNeutralProjectedMidX']));pic[:,x:x+1]=[42,151,92]
        o=v0['views'][str(y)]
        obsboard.append((f"{t['actualAuthorKey']} {y:+d} deg near RGB red {o['actualObservedCue']['actualPixels']} px {'qualified' if o['qualified']else 'abstain'}",[im,pic]))
    if not c['caseQualified']:
        rows.append({'case':case,'sourceCaseQualified':False,'actualAuthorKeyForAcquisitionOnly':t['actualAuthorKey'],'actualSourceViewsQualified':v0['qualifiedActiveYaw'],'scope':'Entire native target refused by actual RGB cue; no fit and no held geometry/metrics.'});continue
    p=D/f'truth-private/{case}-P.npy';assert sha(p)==t['actualTrueTargetSHA'];P=np.load(p);assert np.array_equal(P,m.points(t['actualAuthorKey'],1.))
    aP={'source':P};arms={}
    for a in c['arms']:
        fn=D/f'results/candidates-private/{case}-{a["arm"]}-P.npy';assert sha(fn)==a['actualFrozenCandidateSHA'];q=np.load(fn);assert np.array_equal(q,m.points(a['nativeKey'],a['strength']))
        aP[a['arm']]=q;arms[a['arm']]=a
    outside=np.setdiff1d(np.arange(len(P)),m.nativeSupport);moved=np.flatnonzero(np.linalg.norm(P-m.P,axis=1)>1e-7)
    rr={'case':case,'sourceCaseQualified':True,'actualAuthorTarget':t,'arms':{},'trainingActualVisibilityDiagnosis':{},'heldViews':{},'actualNativeStress':{}}
    for n,a in arms.items():
        q=aP[n];rr['arms'][n]={'actualSelectedOpticalP':norm(q[m.visibleOpticalV],P[m.visibleOpticalV]),'actualAllNativeP':norm(q,P),'actualMovedAuthorNativeP':norm(q[moved],P[moved]),'allNonGazeNativePExact':np.array_equal(q[outside],P[outside]),'actualNativeBranchMatches':a['nativeKey']==t['actualAuthorKey'],'actualStrengthErrorIfSameBranch':abs(1-a['strength'])if a['nativeKey']==t['actualAuthorKey']else None,'observedShiftRMSEPx':float(np.sqrt(a['actualFinalObservedShiftScore']))}
    for y in c['actualActiveYaw']:
        z=nr[str(y)];roi=roi_for(z['roi']);side=z['roi']['nearSourceOpticalSide']
        r=m.render(P,y,extra=True);actual=np.asarray(Image.open(D/f'observations/{case}-{y:+d}.png'));assert np.array_equal(r['rgb'],actual)
        mask=cue(actual)&roi;owner=r['owner'];truthNear=np.isin(owner,m.eyeIDs[0 if side>0 else 1])
        truthAny=r['visibleOptics'];iso=m.render(P,y,side=side);si=stat(cue(iso)&roi)
        rr['trainingActualVisibilityDiagnosis'][str(y)]={'actualNearROISourceCuePixels':int(mask.sum()),'actualTargetCueNearEyeOwnerPrecisionEvaluatorOnly':float((mask&truthNear).sum()/mask.sum()),'actualTargetCueAnyOpticsOwnerPrecisionEvaluatorOnly':float((mask&truthAny).sum()/mask.sum()),'actualTargetIsolatedNearCuePixelsEvaluatorOnly':si['actualPixels'],'actualVisibleToIsolatedNearCuePixelRatio':float(mask.sum()/si['actualPixels'])if si['actualPixels']else None}
        panel=[overlay(actual,mask)]
        for n in 'AB':
            a=aP[n];q=m.render(a,y,side=side if n=='A'else None);full=m.render(a,y)
            panel.extend([overlay(q,cue(q)&roi),overlay(full,cue(full)&roi)])
        fitboard.append((f"{t['actualAuthorKey']} {y:+d} deg A/B inferred {arms['A']['strength']:.3f}/{arms['B']['strength']:.3f}",panel))
    for y in HELD:
        r={n:m.render(p,y,extra=True)for n,p in aP.items()}
        v={'actualRGBSHA':{},'metricArms':{}}
        for n,z in r.items():
            f=H/f'{case}-{n}-{y:+d}.png';v['actualRGBSHA'][n]=write_actual(f,z['rgb'])
            if n!='source':v['metricArms'][n]=held_score(r['source'],z)
        panel=[r['source']['rgb'],r['A']['rgb'],r['B']['rgb']]
        for n in 'AB':
            q=r[n]['clay'].copy();q[r[n]['wire']]=[116,70,32];panel.append(outline(q,r['source']['visibleOptics'],[230,28,49]))
        heldboard.append((f"{t['actualAuthorKey']} true held {y:+d} deg; A/B true optical",panel));rr['heldViews'][str(y)]=v
    states=[('originalIdentity',np.zeros_like(P)),('nativeBlink',m.orig.G['shapes']['blink']),('nativeMouthA',m.orig.G['shapes']['A'])]
    for state,d in states:
        tP=P+d;p0,d0=physical(tP);z={'actualTrueSourcePairs':{k:len(v)for k,v in p0.items()},'actualTrueSourceDegenerateCounts':list(map(len,d0)),'arms':{}}
        for n in 'AB':
            q=aP[n]+d;p1,d1=physical(q)
            z['arms'][n]={'categories':record(p1,p0),'newDegenerateIDs':[sorted(a-b)for a,b in zip(d1,d0)],'allUnchangedNonGazeNativeP':np.array_equal(q[outside],tP[outside])}
        rr['actualNativeStress'][state]=z
    for n,z in rr['arms'].items():
        vv=[q['metricArms'][n]for q in rr['heldViews'].values()]
        def mean(k):
            u=[r[k]for r in vv if r[k] is not None];return float(np.mean(u))if u else None,len(u)
        for k in ['actualVisibleRedCueIoU','actualVisibleOpticalIoU','actualCommonVisibleOpticalDepthMAEMM']:
            val,count=mean(k);z['heldMean_'+k]=val;z['heldSupportViews_'+k]=count
        z['actualNovelOpticalStrictPairOccurrences']=sum(len(u['newVsTrueSourcePairIDs'])for q in rr['actualNativeStress'].values()for u in q['arms'][n]['categories'].values())
        z['actualNovelOpticalDegenerateOccurrences']=sum(len(u)for q in rr['actualNativeStress'].values()for u in q['arms'][n]['newDegenerateIDs'])
    rows.append(rr);print(case,{n:{'nativeOpticsRMS':round(z['actualSelectedOpticalP']['RMSMM'],6),'redHeldIoU':z['heldMean_actualVisibleRedCueIoU'],'opticalHeldIoU':z['heldMean_actualVisibleOpticalIoU'],'novelIDsOccurrences':z['actualNovelOpticalStrictPairOccurrences']}for n,z in rr['arms'].items()},flush=True)
qrows=[c for c in rows if c['sourceCaseQualified']]
agg={}
for n in 'AB':
    z=[q['arms'][n]for q in qrows]
    def mg(k):return float(np.mean([r[k]for r in z if r[k]is not None]))
    q={'actualQualifiedCaseCount':len(z),'actualMeanSelectedOpticsRMSMM':float(np.mean([r['actualSelectedOpticalP']['RMSMM']for r in z])),'actualWorstSelectedOpticsRMSMM':max(r['actualSelectedOpticalP']['RMSMM']for r in z),'actualWorstSelectedOpticsP95MM':max(r['actualSelectedOpticalP']['p95MM']for r in z),
       'heldMeanVisibleRedCueIoU':mg('heldMean_actualVisibleRedCueIoU'),'heldMeanActualOpticsIoU':mg('heldMean_actualVisibleOpticalIoU'),'heldMeanCommonOpticalDepthMM':mg('heldMean_actualCommonVisibleOpticalDepthMAEMM'),
       'actualNovelOpticalStrictPairOccurrences':sum(r['actualNovelOpticalStrictPairOccurrences']for r in z),'actualNovelDegenerateOccurrences':sum(r['actualNovelOpticalDegenerateOccurrences']for r in z),'allNonGazeNativePExact':all(r['allNonGazeNativePExact']for r in z)}
    q['gates']={'nativeSelectedOpticsRMS':q['actualWorstSelectedOpticsRMSMM']<=1,'nativeSelectedOpticsP95':q['actualWorstSelectedOpticsP95MM']<=2,'heldBothOpticalIoU':q['heldMeanVisibleRedCueIoU']>=.95 and q['heldMeanActualOpticsIoU']>=.95,'heldCommonOpticalDepth':q['heldMeanCommonOpticalDepthMM']<=1,'noNovelStrictOrDegenerate':q['actualNovelOpticalStrictPairOccurrences']==0 and q['actualNovelDegenerateOccurrences']==0,'nonGazePExact':q['allNonGazeNativePExact']};agg[n]=q
a,b=agg['A'],agg['B'];x=a['actualMeanSelectedOpticsRMSMM']
relative={'opticsRMSGainOrNoninferiority':b['actualMeanSelectedOpticsRMSMM']<=(.7*x if x>.25 else x+.1),'heldOrdinaryRedIoUNoninferior':b['heldMeanVisibleRedCueIoU']>=a['heldMeanVisibleRedCueIoU']-.01,'heldActualOpticalIoUNoninferior':b['heldMeanActualOpticsIoU']>=a['heldMeanActualOpticsIoU']-.01,'heldVisibleOpticalDepthNoninferior':b['heldMeanCommonOpticalDepthMM']<=a['heldMeanCommonOpticalDepthMM']+.1,'noNovelPhysicalRegression':b['actualNovelOpticalStrictPairOccurrences']<=a['actualNovelOpticalStrictPairOccurrences'],'BAllModelGates':all(b['gates'].values())}
out={'protocolSHA':sha(D/'protocol.md'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualAuthorTargetLockSHA':sha(D/'truth-private/author-target.json'),'actualCases':rows,'cohortActualSourceQualification':{'eligible':len(qrows),'requested':len(rows),'minimumEligibleForMatchedFit':2,'fullCohortQualified':len(qrows)==len(rows)},'aggregate':agg,'relativeGates':relative,'actualEvaluatorNumericSec':time.perf_counter()-T0,'boards':{},'scope':'Actual 2/3 source eligible native authored directional gaze keys. One ordinary measured color-cue forward visibility ablation. Actual source target owner precision only after fit, source-relative selected optics identity/blink/mouth stress. No synthetic/general new-source or hard under-gaze target assumption.'}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2))
def board(rows,title,headers,name,cell=230):
    if not rows:return
    img=Image.new('RGB',(len(headers)*cell+16,76+(cell+24)*len(rows)),(245,248,250));d=ImageDraw.Draw(img);font=lambda s:ImageFont.load_default(size=s)
    d.text((8,8),title,font=font(20),fill=(24,31,47))
    for j,t in enumerate(headers):d.text((8+j*cell,42),t,font=font(15),fill=(25,36,54))
    for i,(tag,vs)in enumerate(rows):
        y=66+i*(cell+24);d.text((8,y),tag,font=font(14),fill=(25,35,48))
        for j,z in enumerate(vs):
            p=Image.fromarray(z);p.thumbnail((cell,cell));img.paste(p,(8+j*cell,y+20))
    img.save(D/'results'/name,quality=92)
board(obsboard,'Actual RGB input: near optical red cue (blue); fixed source ROI boundary (green)',['Actual observed RGB','Only measured red cue qualified'],'actual-observation-and-abstention.jpg',cell=320)
board(fitboard,'Actual observed near color cue / same native function, different visibility operator',['Actual source observed cue','A isolated expectation','A actual full head','B visible expectation','B actual full head'],'actual-fit-visibility-board.jpg')
board(heldboard,'New held actual native gaze / true source optical boundary in red',['Exact source gaze','Native A','Native B','A clay and wire','B clay and wire'],'actual-held-gaze-board.jpg')
out['boards']={k:sha(D/'results'/k)for k in ['actual-observation-and-abstention.jpg','actual-fit-visibility-board.jpg','actual-held-gaze-board.jpg']}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2));print(json.dumps({'aggregate':agg,'relative':relative,'numericSec':out['actualEvaluatorNumericSec']},indent=2),flush=True)
