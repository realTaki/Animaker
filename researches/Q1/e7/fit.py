"""Matched deterministic yaw and ear inverse, reads only known source prior and observed RGB.
No acquisition/evaluator private files/true yaw/true author identity/held.
"""
from ear_model import *
import time
assert not (D/'results/candidate-freeze.json').exists()
m=EarModel();obs=json.loads((D/'observations/observation-lock.json').read_text())
assert obs['protocolSHA']==sha(D/'protocol.md') and obs['neutralSourceQualificationSHA']==sha(D/'results/neutral-gauge-qualification.json')
assert obs['sourceFBXSHA']==m.orig.rawSHA and obs['sourceAtlasSHA']==m.orig.textureSHA
source={}
for c,row in obs['actualCases'].items():
    source[c]={}
    for v,z in row['views'].items():
        p=D/f'observations/{c}-{v}.png';assert sha(p)==z['rgbSHA']
        ms=observed_masks(np.asarray(Image.open(p)));assert int(ms['contour'].sum())==z['ordinaryForegroundPixels'] and int(ms['stableOpticalPigment'].sum())==z['ordinaryOpticalPigmentPixels']
        source[c][v]=ms
t=time.perf_counter()
coarse=np.arange(-80,80+2,2,dtype=float)
bank=[(float(y),observed_masks(m.render(m.P,y)))for y in coarse]
bt=time.perf_counter()-t
CF=D/'results/candidates-private';CF.mkdir()
rows=[]
for c,views in source.items():
    rr={'case':c,'sourceQualified':obs['actualCases'][c]['allSourceObservedViewsQualified'],'arms':[]}
    if not rr['sourceQualified']:rr['disposition']='source qualification abstain';rows.append(rr);continue
    for arm,cue in [('A','contour'),('B','stableOpticalPigment')]:
        t=time.perf_counter();camrows={}
        for v,ms in views.items():
            sc=sorted([(iou(q[cue],ms[cue]),yaw)for yaw,q in bank],key=lambda q:(-q[0],q[1]))
            y0=sc[0][1];fine=np.clip(y0+np.arange(-8,9)*.25,-80,80)
            fs=[]
            for y in fine:
                q=observed_masks(m.render(m.P,y));fs.append((iou(q[cue],ms[cue]),float(y)))
            sf=sorted(fs,key=lambda q:(-q[0],q[1]));score,y=sf[0]
            camrows[v]={'estimatedYaw':y,'bestCueIoU':score,'qualified':score>=.75,'bestCoarseYaw':y0,'coarseBankIoUByYaw':sc,'coarseBestMargin':sc[0][0]-sc[1][0],'fineIoUByYaw':fs,'fineBestMargin':sf[0][0]-sf[1][0],'sharedBankCharged':len(bank),'actualFineRenders':len(fs)}
        rec={'arm':arm,'cameraCue':cue,'cameras':camrows,'allCameraQualified':all(z['qualified']for z in camrows.values()),'cameraBudgetEachView':98}
        if not rec['allCameraQualified']:
            rec['disposition']='camera qualification abstain';rec['elapsedSec']=time.perf_counter()-t;rr['arms'].append(rec);print(c,arm,'camera abstain',flush=True);continue
        def value(k,w):
            p=m.points(k,w);return [(v,iou(observed_masks(m.render(p,z['estimatedYaw']))['contour'],views[v]['contour']))for v,z in camrows.items()]
        candidates=[(None,0.)]+[(k,s)for k in KEYS for s in (.25,.50,.75,1.)]
        b=[]
        for k,w in candidates:
            v=value(k,w);b.append({'key':k,'strength':float(w),'meanContourIoU':float(np.mean([x[1]for x in v])),'perViewIoU':v})
        order=sorted(b,key=lambda q:-q['meanContourIoU'])
        best=order[0];k=best['key']if best['key']is not None else next(x['key']for x in order if x['key']is not None)
        fine=np.clip(best['strength']+np.arange(-10,11)*.025,0,1);fs=[]
        for w in fine:
            v=value(k,w);fs.append({'key':k,'strength':float(w),'meanContourIoU':float(np.mean([x[1]for x in v])),'perViewIoU':v})
        # Include bank winner (already evaluated) to avoid degrading; stable original ordering.
        r=sorted([best]+fs,key=lambda q:-q['meanContourIoU'])[0]
        p=m.points(r['key'],r['strength']);fn=CF/f'{c}-{arm}-P.npy';np.save(fn,p)
        rec.update({'disposition':'fit complete','nativeKey':r['key'],'strength':r['strength'],'actualCandidateSHA':sha(fn),'bestShapeTrainMeanContourIoU':r['meanContourIoU'],'bestShapeTrainPerViewIoU':r['perViewIoU'],'commonShapeBankAllProposals':b,'shapeLocalRefineAllProposals':fs,'shapeChargedProposals':len(b)+len(fs),'actualShapeRenderCalls':(len(b)+len(fs))*len(views),'elapsedSec':time.perf_counter()-t})
        rr['arms'].append(rec)
        print(c,arm,'camera',[(v,r['estimatedYaw'],round(r['bestCueIoU'],4))for v,r in camrows.items()],'shape',rec['nativeKey'],rec['strength'],'train IoU',rec['bestShapeTrainMeanContourIoU'],'sec',round(rec['elapsedSec'],1),flush=True)
    rows.append(rr)
q={'protocolSHA':sha(D/'protocol.md'),'sourceObservationLockSHA':sha(D/'observations/observation-lock.json'),'actualFitCodeSHA':sha(D/'fit.py'),'commonNeutralBankActualRenders':len(bank),'commonNeutralBankRuntimeSec':bt,'actualCases':rows,'scope':'Actual source-neutral prior RGB and observed opaque source RGBs only; real native ear branch forward candidates. No true target camera/shape P/key or held access.'}
(D/'results/candidate-freeze.json').write_text(json.dumps(q,indent=2));print('candidate freeze',sha(D/'results/candidate-freeze.json'),flush=True)
