"""Capture only actual original author stored native gaze targets at fixed known training views."""
from gaze_model import *
m=Gaze();n=json.loads((D/'results/neutral-observation-lock.json').read_text());assert n['sourceFBXSHA']==m.orig.rawSHA
private={};actual={}
for case,k in [('case01','PUPIL_right'),('case02','PUPIL_top'),('case03','PUPIL_under')]:
    p=m.points(k,1.);fn=D/f'truth-private/{case}-P.npy';np.save(fn,p);private[case]={'actualAuthorKey':k,'nativeStoredWeight':1.,'actualTrueTargetSHA':sha(fn)}
    rows={}
    for y in TRAIN:
        r=m.render(p,y,extra=True);rgb=r['rgb'];q=obs_xy(rgb,roi_for(n['actualNeutralRows'][str(y)]['roi']));h=np.any(rgb!=240,axis=2)
        clip=bool(h[0].any()or h[-1].any()or h[:,0].any()or h[:,-1].any())
        f=D/f'observations/{case}-{y:+d}.png';Image.fromarray(rgb).save(f)
        rows[str(y)]={'rgbSHA':sha(f),'actualObservedCue':q,'clipped':clip,'actualWinnerAlphaUnder128':r['winnerAlphaUnder128'],'qualified':q['centroidXY']is not None and not clip and r['winnerAlphaUnder128']==0}
    active=[int(y)for y,z in rows.items()if z['qualified']]
    elig=len(active)>=2 and any(y<0 for y in active)and any(y>0 for y in active)
    actual[case]={'views':rows,'qualifiedActiveYaw':active,'caseQualified':elig}
    print(case,[(y,z['actualObservedCue']['actualPixels'],z['qualified'])for y,z in rows.items()],'eligible',elig,flush=True)
(D/'truth-private/author-target.json').write_text(json.dumps(private,indent=2))
out={'protocolSHA':sha(D/'protocol.md'),'actualNeutralObservationLockSHA':sha(D/'results/neutral-observation-lock.json'),'sourceFBXSHA':m.orig.rawSHA,'sourceAtlasSHA':m.orig.textureSHA,'actualCases':actual,'privateAuthorTargetLockSHA':sha(D/'truth-private/author-target.json'),'actualEligibleCaseCount':sum(x['caseQualified']for x in actual.values()),'cohortFitAuthorizedByActualGate':sum(x['caseQualified']for x in actual.values())>=2,'scope':'Actual ordinary target source RGB only. No target source XYZ/part masks or hidden landmarks in fit input; no held target acquisition.'}
(D/'observations/observation-lock.json').write_text(json.dumps(out,indent=2));print('obs lock',sha(D/'observations/observation-lock.json'),'cohort',out['actualEligibleCaseCount'])
