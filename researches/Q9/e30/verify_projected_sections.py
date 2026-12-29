"""Postfreeze parity actual source RGB/recorded proposals, exact sampled-strength ambiguity.
No new source/target rendering or inference."""
from hand_model import D,sha,foreground,camera,STATIONS,HALFSLAB
from projected_sections import *
import json,numpy as np
from PIL import Image
N=json.loads((D/'results/neutral-prior-lock.json').read_text())['actualNeutral'];O=json.loads((D/'observations/observation-lock.json').read_text());F=json.loads((D/'results/candidate-freeze.json').read_text());E=json.loads((D/'results/evaluation.json').read_text())
checks=0;imgs=0
def check(fn,arm,v,ref):
    global checks,imgs
    im=np.asarray(Image.open(fn));cam=camera(arm,v);q=slab_sections(foreground(im),pixels_per_metre=512/cam.span,horizontal_center_m=cam.target@cam.axes[0],up_center_m=cam.target@cam.axes[1],stations_m=STATIONS,half_slab_m=HALFSLAB)
    assert q==ref['measurements'];assert sha(fn)==ref['actualRGBSHA'];checks+=len(q);imgs+=1
for arm,vs in N.items():
    for v,r in vs.items():check(D/f'results/neutral-{arm}-{v}.png',arm,v,r)
for c,r in O['actualCases'].items():
    for arm,vs in r['observations'].items():
        for v,z in vs.items():check(D/f'observations/{c}-{arm}-{v}.png',arm,v,z)
props=0;reschecks=0;finalchecks=0;diag=[]
for c in F['actualCases']:
    row={'case':c['case'],'arms':[]}
    for a in c['arms']:
        arm=a['arm'];s=a['actualObservedShiftMM']
        x=np.asarray([z for v in s.values()for z in v.values()]).ravel();d=abs(x)>1e-9
        def score(records):
            global reschecks
            arr=[]
            for v,z in records.items():
                for k,w in z.items():
                    n=N[arm][v]['measurements'][k]['observedOuterLowHighTotalThicknessMM']
                    target=O['actualCases'][c['case']]['observations'][arm][v]['measurements'][k]['observedOuterLowHighTotalThicknessMM']
                    pred=w['actualPredictedMeasurement']['observedOuterLowHighTotalThicknessMM']
                    r=section_delta_residual(target,n,pred,n);assert r.tolist()==w['actualResidualMM'];arr.extend(r.tolist());reschecks+=1
            return float(np.mean(np.square(arr)))
        for k in a['actualShapeBankProposals']+a['actualFineProposals']:
            assert score(k['actualPerStation'])==k['meanSquaredMeasuredDeltaMM'];props+=1
        assert score(a['actualFinalStationRecords'])==a['actualFinalDataScore'];finalchecks+=1
        zs=sorted(set(q['strength']for q in a['actualFineProposals']if q['meanSquaredMeasuredDeltaMM']==0.0))
        allsample=sorted(set(q['strength']for q in a['actualFineProposals']))
        row['arms'].append({'arm':arm,'actualObservedScalarCount':len(x),'actualNonzeroMeasuredDeltaCount':int(d.sum()),'actualMinNonzeroDeltaMM':float(abs(x[d]).min()),'actualMaxAbsDeltaMM':float(abs(x).max()),'actualSampledFineUniqueStrengths':allsample,'actualExactZeroMeasuredDeltaStrengthSamples':zs,'actualFineZeroSampleSpan':float(max(zs)-min(zs))if zs else None,'actualTieChosenStrength':a['strength']})
    diag.append(row)
def reject(fn,*a,**k):
    try:fn(*a,**k)
    except ValueError:return
    raise AssertionError('accepted invalid')
im=foreground(np.asarray(Image.open(D/'results/neutral-A-front.png')))
kw={'pixels_per_metre':512/1.3,'horizontal_center_m':0.,'up_center_m':.589,'stations_m':STATIONS,'half_slab_m':.0015}
for k,v in [('pixels_per_metre',True),('half_slab_m',-.1),('stations_m',[.3,.3]),('horizontal_center_m',float('nan'))]:
    q=dict(kw);q[k]=v;reject(slab_sections,im,**q)
reject(slab_sections,im.astype(np.uint8),**kw)
reject(section_delta_residual,None,[1,2,3],[1,2,3],[1,2,3])
reject(section_delta_residual,[1,2,3],[1,2,3],[1,2,3],[1j,2,3])
reject(section_delta_residual,[1,2,3],[1,2,3],None,[1,2,3],missing_mm=False)
out={'actualModuleSHA':sha(D/'projected_sections.py'),'actualCandidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualEvaluationSHA':sha(D/'results/evaluation.json'),'actualRGBReadbackImages':imgs,'actualPhysicalSlabRecordParity':checks,'actualRecordedProposalScoreParity':props,'actualPerStationResidualParityIncludingFinal':reschecks,'actualFinalScoreParity':finalchecks,'invalidContractGuards':8,'actualStrengthSampleAmbiguity':diag,'scope':'Actual post-freeze source RGB and stored proposal arithmetic, same original native source branch and actual source measurement resolution. Discrete exact-zero tested strengths, not continuous uniqueness/CI or noise robustness. No new renderer/fit.'}
(D/'results/projected-section-readback.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
