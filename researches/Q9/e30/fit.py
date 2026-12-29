"""Matched ordinary RGB hand/forearm physical section measurement function inverse.
No actual author target P/key or true held positions/part masks. Two actual observation resolutions.
"""
from hand_model import *
import time
assert not (D/'results/candidate-freeze.json').exists()
n=json.loads((D/'results/neutral-prior-lock.json').read_text());o=json.loads((D/'observations/observation-lock.json').read_text())
assert o['protocolSHA']==sha(D/'protocol.md')and o['neutralPriorLockSHA']==sha(D/'results/neutral-prior-lock.json')and o['priorOnlySHA']==sha(D/'prior-private/local-only.npz')
if not o['cohortFitGate']:print('Actual source qualification cohort gate failed. No inference.');sys.exit(0)
a=np.load(D/'prior-private/local-only.npz');assert set(a.files)=={'P','F','D'};P,F,G=a['P'],a['F'],a['D'];assert G.shape==(4,8421,3)
neutral=n['actualNeutral'];CF=D/'results/candidates-private';CF.mkdir()
rows=[]
for c,r in o['actualCases'].items():
    z={'case':c,'actualCaseQualified':r['actualCaseQualified'],'arms':[]}
    if not r['actualCaseQualified']:z['disposition']='source actual station eligibility abstain';rows.append(z);continue
    for arm in 'AB':
        t=time.perf_counter();target={};shifts={}
        for v,d in r['observations'][arm].items():
            fn=D/f'observations/{c}-{arm}-{v}.png';assert sha(fn)==d['actualRGBSHA'];rgb=np.asarray(Image.open(fn));q=measure(rgb,camera(arm,v));assert q==d['measurements']and border_ok(rgb,arm)
            target[v]=q;shifts[v]={k:(np.asarray(x['observedOuterLowHighTotalThicknessMM'])-np.asarray(neutral[arm][v]['measurements'][k]['observedOuterLowHighTotalThicknessMM'])).tolist()for k,x in q.items()}
        def value(k,w):
            p=points(P,G,k,w);res=[];per={}
            for v in VIEWS:
                rgb=render(p,F,camera(arm,v));q=measure(rgb,camera(arm,v));data={}
                for sta,x in q.items():
                    n0=neutral[arm][v]['measurements'][sta]['observedOuterLowHighTotalThicknessMM']
                    d=np.asarray(x['observedOuterLowHighTotalThicknessMM'])-n0 if x['qualified']else None
                    e=np.asarray([15.,15.,15.])if d is None else d-shifts[v][sta]
                    res.extend(e.tolist());data[sta]={'actualPredictedMeasurement':x,'actualPredictedShiftMM':None if d is None else d.tolist(),'actualResidualMM':e.tolist()}
                per[v]=data
            return {'nativeKey':k,'strength':float(w),'meanSquaredMeasuredDeltaMM':float(np.mean(np.square(res))),'actualPerStation':per}
        b=[value(None,0.)]+[value(k,w)for k in KEYS for w in (.25,.50,.75,1.)]
        order=sorted(b,key=lambda a:a['meanSquaredMeasuredDeltaMM']);first=order[0];k=first['nativeKey']if first['nativeKey']is not None else next(q['nativeKey']for q in order if q['nativeKey']is not None)
        fs=[value(k,w)for w in np.clip(first['strength']+np.arange(-10,11)*.025,0,1)]
        q=sorted([first]+fs,key=lambda a:a['meanSquaredMeasuredDeltaMM'])[0]
        fn=CF/f'{c}-{arm}-P.npy';np.save(fn,points(P,G,q['nativeKey'],q['strength']))
        rec={'arm':arm,'observedSourceResolutionMMPerPx':1000*GAUGE[arm][1]/SIZE[0],'actualObservedShiftMM':shifts,'actualScalarObservationCount':78,'nativeKey':q['nativeKey'],'strength':q['strength'],'candidateSHA':sha(fn),'actualFinalDataScore':q['meanSquaredMeasuredDeltaMM'],'actualFinalStationRecords':q['actualPerStation'],'actualBankBestMargin':order[1]['meanSquaredMeasuredDeltaMM']-order[0]['meanSquaredMeasuredDeltaMM'],'actualShapeBankProposals':b,'actualFineProposals':fs,'actualRenderCount':(len(b)+len(fs))*2,'actualElapsedSec':time.perf_counter()-t}
        z['arms'].append(rec);print(c,arm,q['nativeKey'],q['strength'],'deltaRMSE',np.sqrt(q['meanSquaredMeasuredDeltaMM']),'bankGap',rec['actualBankBestMargin'],'renders',rec['actualRenderCount'],'sec',round(rec['actualElapsedSec'],2),flush=True)
    rows.append(z)
q={'protocolSHA':sha(D/'protocol.md'),'neutralPriorLockSHA':sha(D/'results/neutral-prior-lock.json'),'observationLockSHA':sha(D/'observations/observation-lock.json'),'localOnlySourceSHA':sha(D/'prior-private/local-only.npz'),'actualFitCodeSHA':sha(D/'fit.py'),'actualCases':rows,'scope':'Actual source RGB physical station support and known local original native source dictionary. No target true P/author identity/part masks or held read.'}
(D/'results/candidate-freeze.json').write_text(json.dumps(q,indent=2));print('candidate freeze',sha(D/'results/candidate-freeze.json'),flush=True)
