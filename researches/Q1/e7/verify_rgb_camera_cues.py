"""Post-freeze actual source RGB/recorded score parity, no fresh fit, no fresh render."""
from ear_model import D,sha,observed_masks,RED_ROWS
from rgb_camera_cues import *
import json
from PIL import Image
f=json.loads((D/'results/candidate-freeze.json').read_text());e=json.loads((D/'results/evaluation.json').read_text());o=json.loads((D/'observations/observation-lock.json').read_text())
neutral=json.loads((D/'results/neutral-gauge-qualification.json').read_text())
obsp={};actual=[]
def read(fn):
    a=np.asarray(Image.open(fn));q=observed_masks(a)
    x=flat_background_foreground(a);y=chromatic_region(a,row_bounds=RED_ROWS)
    assert np.array_equal(x,q['contour'])and np.array_equal(y,q['stableOpticalPigment'])
    actual.append({'actualRGBSHA':sha(fn),'actualForegroundPixels':int(x.sum()),'actualOpticalPixels':int(y.sum())})
    return x,y
for q in neutral['neutralActualViews']:read(D/f"results/neutral-{q['nominalNeutralYaw']:+d}.png")
for c,z in o['actualCases'].items():
    obsp[c]={}
    for v,k in z['views'].items():
        fn=D/f'observations/{c}-{v}.png';assert sha(fn)==k['rgbSHA'];obsp[c][v]=read(fn)
inv=[]
for v in obsp['case01']:
    a,b=obsp['case01'][v],obsp['case02'][v]
    inv.append({'view':v,'opticalPigmentBitExactAcrossActualEarVariants':np.array_equal(a[1],b[1]),'actualChangedForegroundPixels':int((a[0]^b[0]).sum())})
assert all(x['opticalPigmentBitExactAcrossActualEarVariants']for x in inv)
rr=[]
for c in f['actualCases']:
 for a in c['arms']:
    for v,z in a['cameras'].items():
        r=rank_yaw_scores(z['coarseBankIoUByYaw']);r2=rank_yaw_scores(z['fineIoUByYaw'])
        assert r['yaw']==z['bestCoarseYaw']and r['margin']==z['coarseBestMargin']
        assert r2['yaw']==z['estimatedYaw']and r2['IoU']==z['bestCueIoU']and r2['margin']==z['fineBestMargin']and r2['qualified']==z['qualified']
        rr.append({'case':c['case'],'arm':a['arm'],'view':v,'actualFineBestIoU':r2['IoU'],'actualFineBestGap':r2['margin'],'actualCoarseBestGap':r['margin']})
held=[]
for c in e['actualCases']:
    for y,v in c['heldViews'].items():
        h=v['actualSourceAndCandidateRGBSHA'];assert len(set(h.values()))==1
        held.append({'case':c['case'],'yawKnownHeldOnly':int(y),'sourceAndAAndBRGBSHA':h['source']})
def reject(fn,*args,**kw):
    try:fn(*args,**kw)
    except ValueError:return
    raise AssertionError('accepted invalid argument')
a=np.asarray(Image.open(D/'results/neutral-+0.png'))
reject(flat_background_foreground,a,background=(False,0,0))
reject(chromatic_region,a,primary=True)
reject(chromatic_region,a,row_bounds=(-1,300))
reject(chromatic_region,a,excess=(80,-2))
reject(rank_yaw_scores,[(1.1,0),(0.,1)])
reject(rank_yaw_scores,[(1.,float('nan')),(0.,1)])
reject(rank_yaw_scores,[(1.,0)])
out={'actualModuleSHA':sha(D/'rgb_camera_cues.py'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualEvaluationSHA':sha(D/'results/evaluation.json'),'actual13RGBParity':actual,'actualCrossEarVariantCueInvariance':inv,'actual12CameraScoreRankParity':rr,'actualHeld10RGBSourceABByteExact':held,'badArgumentGuards':7,'scope':'Post-freeze actual RGB masks and existing bank/refine score ranking parity (not original forward bank geometry replay). Cue-specific IoU margin not noise CI or directly comparable uncertainty. Actual optical cue invariant in these same-source three views; both methods actual exact yaw/shape, no superiority or general robustness. No rerender/refit.'}
(D/'results/rgb-camera-cue-replay.json').write_text(json.dumps(out,indent=2));print(json.dumps({'invariance':inv,'scoreGaps':rr,'heldExact':len(held),'RGBParity':len(actual)},indent=2))
