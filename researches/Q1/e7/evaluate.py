"""Actual true author/yaw and new held source views only after candidate freeze.
Original known native source host overlap and inherited expression stress, no further fitting.
"""
from ear_model import *
from base.qa.strict_crossing_gate import exact,cross_exact
from PIL import ImageDraw,ImageFont
import time
T0=time.perf_counter();m=EarModel()
fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text())
assert fr['protocolSHA']==sha(D/'protocol.md')and fr['sourceObservationLockSHA']==sha(D/'observations/observation-lock.json')
assert ob['privateEvaluatorTargetLockSHA']==sha(D/'truth-private/author-camera-target.json')
truth=json.loads((D/'truth-private/author-camera-target.json').read_text())
HELD=[-58,-13,43,85,135];assert not any(y in q['trueYawByView'].values()for q in truth.values()for y in HELD)
H=D/'results/held';H.mkdir(exist_ok=True)
def Pmetric(q,t):
    d=np.linalg.norm(q-t,axis=1)*1000
    return {'N':len(d),'RMSMM':float(np.sqrt(np.mean(d*d))),'p95MM':float(np.percentile(d,95)),'maxMM':float(d.max())}
def pairs_self(p,f):return set(map(tuple,exact(p,f,np.ones(len(f),bool)).tolist()))
def pairs_cross(p,f,g):return set(map(tuple,cross_exact(p,f,p,g).tolist()))
def deg(p,f):
    t=p[f];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);return set(np.flatnonzero(a<1e-12).tolist())
def phys(p):
    A,B=m.earF;skin=m.skinF
    rr={'ear2Self':pairs_self(p,A),'ear3Self':pairs_self(p,B),'ear2Host':pairs_cross(p,A,skin),'ear3Host':pairs_cross(p,B,skin),'ear2Ear3':pairs_cross(p,A,B)}
    # Distinct IDs retained per physical ear component.
    dg=[deg(p,A),deg(p,B)]
    return rr,dg
def contact_record(z,t):
    return {k:{'pairs':len(z[k]),'newVsTruePairIDs':sorted(z[k]-t[k]),'removedVsTrueCount':len(t[k]-z[k])}for k in z}
def outer(r):return observed_masks(r['rgb'])['contour']
def score(a,b):
    aE,bE=a['ear'],b['ear'];ec=aE|bE;com=a['head']&b['head']
    return {'heldWholeRGBForegroundIoU':iou(outer(a),outer(b)),'heldActualVisibleEarIoU':float((aE&bE).sum()/ec.sum())if ec.any() else None,'sourceEarVisiblePixels':int(aE.sum()),'candidateEarVisiblePixels':int(bE.sum()),
            'heldActualCommonVisibleDepthMAEMM':float(abs(a['dep'][com]-b['dep'][com]).mean()*1000),'heldCommonVisiblePixels':int(com.sum()),'actualSourceWinnerAlphaUnder128':a['winnerAlphaUnder128'],'actualCandidateWinnerAlphaUnder128':b['winnerAlphaUnder128']}
def line_overlay(rgb,mask,color):
    edge=mask&~cv2.erode(mask.astype('u1'),np.ones((3,3),np.uint8)).astype(bool)
    out=rgb.copy();out[edge]=color;return out
def write_actual(fn,im):
    if fn.exists():
        import io
        z=io.BytesIO();Image.fromarray(im).save(z,format='PNG');assert z.getvalue()==fn.read_bytes()
    else:Image.fromarray(im).save(fn)
    return sha(fn)
camBoard=[];heldBoard=[];measureBoard=[];results=[]
for c in fr['actualCases']:
    if not c['sourceQualified']:results.append({'case':c['case'],'scope':'source abstain'});continue
    case=c['case'];t=truth[case];pfile=D/f'truth-private/{case}-P.npy';assert sha(pfile)==t['trueTargetSHA']
    P=np.load(pfile);assert np.array_equal(P,m.points(t['nativeArtistKey'],1.))
    actualP={'source':P};fitted={}
    for a in c['arms']:
        if a['disposition']!='fit complete':continue
        n=a['arm'];fn=D/f'results/candidates-private/{case}-{n}-P.npy';assert sha(fn)==a['actualCandidateSHA']
        q=np.load(fn);assert np.array_equal(q,m.points(a['nativeKey'],a['strength']))
        actualP[n]=q;fitted[n]=a
    rr={'case':case,'authorActualTarget':t,'arms':{},'cameraViews':{},'heldViews':{},'nativePhysicalStates':{}}
    nonEar=np.setdiff1d(np.arange(len(P)),m.earV)
    for n,a in fitted.items():
        ys=[abs(cam['estimatedYaw']-t['trueYawByView'][v])for v,cam in a['cameras'].items()]
        rr['arms'][n]={'actualCameraAbsoluteErrorsDeg':ys,'actualCameraMAEDeg':float(np.mean(ys)),'actualCameraMaxErrorDeg':max(ys),'nativeFunctionKeyExact':a['nativeKey']==t['nativeArtistKey'],'nativeStrengthError':abs(a['strength']-1.)if a['nativeKey']==t['nativeArtistKey'] else 1.,'actualEarP':Pmetric(actualP[n][m.earV],P[m.earV]),'actualFullNativeP':Pmetric(actualP[n],P),'nonEarPExact':np.array_equal(actualP[n][nonEar],P[nonEar])}
    for v,y in t['trueYawByView'].items():
        fn=D/f'observations/{case}-{v}.png';obsRGB=np.asarray(Image.open(fn));obsMasks=observed_masks(obsRGB)
        actual=m.render(P,y);assert np.array_equal(actual,obsRGB)
        # Exact source view from actual acquisition.
        p=obsRGB.copy();p[obsMasks['stableOpticalPigment']]=[30,155,255];measureBoard.append((f'{case} {v} actual source yaw {y:+.2f}°',[obsRGB,p]))
        q={'truthYaw':y,'observedRGBSHA':sha(fn),'arms':{}}
        panel=[obsRGB]
        for n in 'AB':
            if n not in fitted:panel.extend([np.full_like(obsRGB,240),np.full_like(obsRGB,240)]);continue
            yy=fitted[n]['cameras'][v]['estimatedYaw'];sourceNeutral=m.render(m.P,yy);shapeRGB=m.render(actualP[n],yy)
            q['arms'][n]={'estimatedYaw':yy,'actualAbsoluteYawErrorDeg':abs(yy-y),'ordinaryTargetVsActualNeutralFullMaskIoU':iou(observed_masks(sourceNeutral)['contour'],obsMasks['contour']),'ordinaryOpticalPigmentIoU':iou(observed_masks(sourceNeutral)['stableOpticalPigment'],obsMasks['stableOpticalPigment']),
                           'actualShapeFitRGBSHA':hashlib.sha256(shapeRGB.tobytes()).hexdigest()}
            panel.extend([line_overlay(sourceNeutral,obsMasks['contour'],[210,20,58]),line_overlay(shapeRGB,obsMasks['contour'],[210,20,58])])
        rr['cameraViews'][v]=q;camBoard.append((f'{t["nativeArtistKey"]} {v} true {y:+.2f}°; A/B est '+ '/'.join(f'{q["arms"][n]["estimatedYaw"]:+.2f}°'if n in q['arms']else'abstain'for n in 'AB'),panel))
    for y in HELD:
        r={n:m.render(q,y,True)for n,q in actualP.items()}
        v={'trueYaw':y,'metricArms':{},'actualSourceAndCandidateRGBSHA':{},'sourceVisibleEarPixels':int(r['source']['ear'].sum())}
        panel=[r['source']['rgb']]
        for n,z in r.items():
            fn=H/f'{case}-{n}-{y:+d}.png';v['actualSourceAndCandidateRGBSHA'][n]=write_actual(fn,z['rgb'])
            if n!='source':v['metricArms'][n]=score(r['source'],z)
        for n in 'AB':
            if n in r:
                panel.append(r[n]['rgb'])
            else:panel.append(np.full_like(r['source']['rgb'],240))
        for n in 'AB':
            if n in r:
                z=r[n]['clay'].copy();z[r[n]['wire']]=[115,64,26];panel.append(line_overlay(z,outer(r['source']),[220,20,40]))
            else:panel.append(np.full_like(r['source']['rgb'],240))
        heldBoard.append((f'{t["nativeArtistKey"]} true fixed held {y:+d}°',panel));rr['heldViews'][str(y)]=v
    stress=[('identity',np.zeros_like(P)),('nativeBlink',m.orig.G['shapes']['blink']),('nativeMouthA',m.orig.G['shapes']['A'])]
    for name,d in stress:
        Pr={n:p+d for n,p in actualP.items()}
        p0,d0=phys(Pr['source']);record={'actualAuthorSourcePairCounts':{k:len(q)for k,q in p0.items()},'actualAuthorEarDegenerateCounts':list(map(len,d0)),'arms':{}}
        for n in fitted:
            z,dg=phys(Pr[n]);record['arms'][n]={'categories':contact_record(z,p0),'newEarDegenerateIDs':[sorted(a-b) for a,b in zip(dg,d0)],'allNonEarNativeStressPExact':np.array_equal(Pr[n][nonEar],Pr['source'][nonEar])}
        rr['nativePhysicalStates'][name]=record
    for n in fitted:
        h=[v['metricArms'][n] for v in rr['heldViews'].values()]
        ear=[z['heldActualVisibleEarIoU']for z in h if z['heldActualVisibleEarIoU'] is not None]
        rr['arms'][n].update({'heldMeanWholeRGBForegroundIoU':float(np.mean([z['heldWholeRGBForegroundIoU']for z in h])),'heldMeanActualVisibleEarIoU':float(np.mean(ear)) if ear else None,'heldVisibleEarViewCount':len(ear),'heldMeanActualCommonVisibleDepthMAEMM':float(np.mean([z['heldActualCommonVisibleDepthMAEMM']for z in h])),
                                'actualNovelStrictPairOccurrences':sum(len(z['newVsTruePairIDs'])for r in rr['nativePhysicalStates'].values()for z in r['arms'][n]['categories'].values()),
                                'actualNovelEarDegenerateOccurrences':sum(len(ids)for r in rr['nativePhysicalStates'].values()for ids in r['arms'][n]['newEarDegenerateIDs'])})
    results.append(rr);print(case,{n:{'yawMAE':z['actualCameraMAEDeg'],'earRMS':z['actualEarP']['RMSMM'],'earHeldIoU':z['heldMeanActualVisibleEarIoU'],'novel':z['actualNovelStrictPairOccurrences']}for n,z in rr['arms'].items()},flush=True)
agg={}
for n in 'AB':
    v=[r['arms'][n]for r in results if n in r.get('arms',{})]
    if not v:agg[n]={'qualifiedCases':0};continue
    h={'qualifiedCases':len(v),'actualMeanCameraMAEDeg':float(np.mean([z['actualCameraMAEDeg']for z in v])),'actualMaxCameraErrorDeg':max(z['actualCameraMaxErrorDeg']for z in v),'actualMeanEarRMSMM':float(np.mean([z['actualEarP']['RMSMM']for z in v])),'actualMaxEarRMSMM':max(z['actualEarP']['RMSMM']for z in v),'actualMaxEarP95MM':max(z['actualEarP']['p95MM']for z in v),
       'heldMeanWholeRGBForegroundIoU':float(np.mean([z['heldMeanWholeRGBForegroundIoU']for z in v])),'heldMeanActualVisibleEarIoU':float(np.mean([z['heldMeanActualVisibleEarIoU']for z in v if z['heldMeanActualVisibleEarIoU']is not None])),'heldMeanCommonVisibleDepthMAEMM':float(np.mean([z['heldMeanActualCommonVisibleDepthMAEMM']for z in v])),'actualNovelStrictPairOccurrences':sum(z['actualNovelStrictPairOccurrences']for z in v),'actualNovelDegenerateOccurrences':sum(z['actualNovelEarDegenerateOccurrences']for z in v),'nonEarAllPExact':all(z['nonEarPExact']for z in v)}
    h['gates']={'allCasesQualified':len(v)==2,'yawMeanAndMax':h['actualMeanCameraMAEDeg']<=1 and h['actualMaxCameraErrorDeg']<=2,'eachEarRMS':h['actualMaxEarRMSMM']<=1,'eachEarP95':h['actualMaxEarP95MM']<=2,'wholeAndEarHeldIoU':h['heldMeanWholeRGBForegroundIoU']>=.99 and h['heldMeanActualVisibleEarIoU']>=.97,'heldCommonDepth':h['heldMeanCommonVisibleDepthMAEMM']<=1,'noNovelStrictOrDegenerate':h['actualNovelStrictPairOccurrences']==0 and h['actualNovelDegenerateOccurrences']==0,'nonEarPExact':h['nonEarAllPExact']}
    # Eligibility included in report separately; absolute seven stated model gates plus source/camera qualification.
    agg[n]=h
relative={}
if agg['A']['qualifiedCases']==agg['B']['qualifiedCases']==2:
    a,b=agg['A'],agg['B'];x=a['actualMeanCameraMAEDeg'];y=a['actualMeanEarRMSMM']
    relative={'yawGainOrNoninferiority':b['actualMeanCameraMAEDeg']<=(.5*x if x>.5 else x+.25),'earGainOrNoninferiority':b['actualMeanEarRMSMM']<=(.7*y if y>.25 else y+.1),'wholeHeldIoUNoninferior':b['heldMeanWholeRGBForegroundIoU']>=a['heldMeanWholeRGBForegroundIoU']-.003,'earHeldIoUNoninferior':b['heldMeanActualVisibleEarIoU']>=a['heldMeanActualVisibleEarIoU']-.01,'heldDepthNoninferior':b['heldMeanCommonVisibleDepthMAEMM']<=a['heldMeanCommonVisibleDepthMAEMM']+.1,'physicalNoninferior':b['actualNovelStrictPairOccurrences']<=a['actualNovelStrictPairOccurrences'],'BAllAbsolute':all(b['gates'].values())}
out={'protocolSHA':sha(D/'protocol.md'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'privateEvaluatorTargetLockSHA':sha(D/'truth-private/author-camera-target.json'),'actualCases':results,'aggregate':agg,'relativeGates':relative,'heldRoster':HELD,'actualNumericEvaluatorSec':time.perf_counter()-T0,'boards':{},'scope':'Actual native CC0 same-source two authored ear-only endpoints. Three camera yaw truth held from fitter, fixed other gauge, source neutral ordinary RGB calibration, same local ear fitter. Native inherited stress and original source-relative ear pair IDs. No new head/pose animation/AI generalization.'}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2))
# Only after numeric receipt actual diagnostic boards (built-in local font).
def board(rows,title,headers,name,cell=230):
    w=len(headers)*cell+16;hh=76+(cell+25)*len(rows);img=Image.new('RGB',(w,hh),(245,248,250));d=ImageDraw.Draw(img);font=lambda n:ImageFont.load_default(size=n)
    d.text((8,8),title,fill=(20,30,43),font=font(20))
    for j,v in enumerate(headers):d.text((8+j*cell,43),v,fill=(30,40,55),font=font(15))
    for i,(tag,cols) in enumerate(rows):
        y=68+i*(cell+25);d.text((8,y),tag,fill=(25,34,48),font=font(14))
        for j,q in enumerate(cols):
            p=Image.fromarray(q);p.thumbnail((cell,cell));img.paste(p,(8+j*cell,y+21))
    img.save(D/'results'/name,quality=92)
board(measureBoard,'Actual observed RGB source / optical pigment (blue overlay)',['Actual original RGB','Stable optical pigment from RGB'],'actual-observation-board.jpg',cell=320)
board(camBoard,'Actual source vs camera-neutral and fitted ear; red outline = source',['Actual source','A neutral at inferred yaw','A ear at inferred yaw','B neutral at inferred yaw','B ear at inferred yaw'],'actual-camera-shape-board.jpg')
board(heldBoard,'Actual new fixed camera views / native ear shape; red true source contour',['Exact true author','A native ear','B native ear','A clay+wire','B clay+wire'],'actual-held-ear-board.jpg')
out['boards']={k:sha(D/'results'/k)for k in ['actual-observation-board.jpg','actual-camera-shape-board.jpg','actual-held-ear-board.jpg']}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2));print(json.dumps({'aggregate':agg,'relative':relative,'actualNumericEvaluatorSec':out['actualNumericEvaluatorSec']},indent=2),flush=True)
