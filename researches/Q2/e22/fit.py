"""Actual optical directional function inverse; same observed centroid shift/known source ROI.
No true target key/XYZ/part masks/held. A isolated source optical projection; B full native visibility.
"""
from gaze_model import *
import time
assert not (D/'results/candidate-freeze.json').exists()
n=json.loads((D/'results/neutral-observation-lock.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text())
assert ob['protocolSHA']==sha(D/'protocol.md')and ob['actualNeutralObservationLockSHA']==sha(D/'results/neutral-observation-lock.json')
if not ob['cohortFitAuthorizedByActualGate']:
    print('No fit: predeclared actual source cohort gate failed.');sys.exit(0)
m=Gaze();assert ob['sourceFBXSHA']==m.orig.rawSHA and ob['sourceAtlasSHA']==m.orig.textureSHA
nr=n['actualNeutralRows'];rois={int(y):roi_for(z['roi'])for y,z in nr.items()}
source={}
for c,r in ob['actualCases'].items():
    source[c]={}
    for y,v in r['views'].items():
        yy=int(y);fn=D/f'observations/{c}-{yy:+d}.png';assert sha(fn)==v['rgbSHA'];q=obs_xy(np.asarray(Image.open(fn)),rois[yy]);assert q==v['actualObservedCue'];source[c][yy]=q
rows=[];CF=D/'results/candidates-private';CF.mkdir()
for c,r in ob['actualCases'].items():
    active=r['qualifiedActiveYaw'];out={'case':c,'caseQualified':r['caseQualified'],'actualActiveYaw':active,'arms':[]}
    if not r['caseQualified']:out['disposition']='source visibility abstain';rows.append(out);continue
    targets={y:np.array(source[c][y]['centroidXY'])-np.array(nr[str(y)]['visibleNeutral']['centroidXY'])for y in active}
    out['actualObservedTargetShiftPx']={str(y):z.tolist()for y,z in targets.items()}
    for arm in 'AB':
        t=time.perf_counter();nb='isolatedNeutral'if arm=='A'else'visibleNeutral'
        def value(k,w):
            p=m.points(k,w);per={};res=[]
            for y in active:
                z=nr[str(y)];a=m.render(p,y,side=z['roi']['nearSourceOpticalSide']if arm=='A'else None);q=obs_xy(a,rois[y])
                pred=None if q['centroidXY']is None else np.array(q['centroidXY'])-np.array(z[nb]['centroidXY'])
                d=np.array([20.,20.])if pred is None else pred-targets[y];res.extend(d.tolist())
                per[str(y)]={'actualForwardCue':q,'predictedShiftPx':None if pred is None else pred.tolist(),'fixedResidualPx':d.tolist()}
            return {'nativeKey':k,'strength':float(w),'meanSquaredPixelResidual':float(np.mean(np.square(res))),'perView':per}
        bank=[value(None,0.)]+[value(k,w)for k in KEYS for w in (.25,.50,.75,1.)]
        s=sorted(bank,key=lambda z:z['meanSquaredPixelResidual']);best=s[0];k=best['nativeKey']if best['nativeKey']is not None else next(q['nativeKey']for q in s if q['nativeKey']is not None)
        fs=[value(k,w)for w in np.clip(best['strength']+np.arange(-10,11)*.025,0,1)]
        z=sorted([best]+fs,key=lambda x:x['meanSquaredPixelResidual'])[0]
        p=m.points(z['nativeKey'],z['strength']);ff=CF/f'{c}-{arm}-P.npy';np.save(ff,p)
        rec={'arm':arm,'actualForwardOperator':'isolatedNearOpticalCue'if arm=='A'else'fullVisibleNativeCue','nativeKey':z['nativeKey'],'strength':z['strength'],'actualFrozenCandidateSHA':sha(ff),'actualFinalObservedShiftScore':z['meanSquaredPixelResidual'],'actualFinalPerView':z['perView'],'actualBankProposals':bank,'actualFineProposals':fs,'actualProposalCount':len(bank)+len(fs),'actualRenderCount':(len(bank)+len(fs))*len(active),'actualElapsedSec':time.perf_counter()-t}
        out['arms'].append(rec);print(c,arm,z['nativeKey'],z['strength'],'shiftRMSE',np.sqrt(z['meanSquaredPixelResidual']),'calls',rec['actualRenderCount'],'sec',round(rec['actualElapsedSec'],2),flush=True)
    rows.append(out)
q={'protocolSHA':sha(D/'protocol.md'),'observationLockSHA':sha(D/'observations/observation-lock.json'),'sourceNeutralObservationLockSHA':sha(D/'results/neutral-observation-lock.json'),'actualFitCodeSHA':sha(D/'fit.py'),'actualCases':rows,'scope':'Actual ordinary RGB source cue displacement only, fixed near ROI, native original known source dictionary, same measurements/candidates/camera. No source target P/identity/part masks or held read.'}
(D/'results/candidate-freeze.json').write_text(json.dumps(q,indent=2));print('candidate freeze',sha(D/'results/candidate-freeze.json'),flush=True)
