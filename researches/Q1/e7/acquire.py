"""Acquisition-only current real original native author endpoints.
True camera/identity are written private for evaluator; fit receives only ordinary RGBs.
"""
from ear_model import *
m=EarModel()
# Actual observation acquisition camera settings within declared known interval.
# Not an injected calibration discrepancy; exact true settings evaluator-only.
TRUE=[-39.25,16.75,67.5]
cases=[('case01','ears_Large'),('case02','ears_long')]
out={};priv={}
for c,k in cases:
    p=m.points(k,1.);fn=D/f'truth-private/{c}-P.npy';np.save(fn,p)
    priv[c]={'nativeArtistKey':k,'actualStoredWeight':1.,'trueYawByView':{f'v{i+1:02d}':float(y)for i,y in enumerate(TRUE)},'trueTargetSHA':sha(fn)}
    views={}
    for i,y in enumerate(TRUE):
        v=f'v{i+1:02d}';r=m.render(p,y,True);rgb=r['rgb'];ms=observed_masks(rgb);h=ms['contour'];z=ms['stableOpticalPigment'];clipped=bool(h[0].any()or h[-1].any()or h[:,0].any()or h[:,-1].any())
        f=D/f'observations/{c}-{v}.png';Image.fromarray(rgb).save(f)
        views[v]={'rgbSHA':sha(f),'ordinaryForegroundPixels':int(h.sum()),'ordinaryOpticalPigmentPixels':int(z.sum()),'clipped':clipped,'actualWinningAtlasAlphaUnder128':r['winnerAlphaUnder128'],'qualified':bool(h.any()and z.sum()>=100 and not clipped and r['winnerAlphaUnder128']==0)}
    print(c,[(v,r['ordinaryOpticalPigmentPixels'],r['qualified'])for v,r in views.items()],flush=True)
    out[c]={'views':views,'allSourceObservedViewsQualified':all(q['qualified']for q in views.values())}
(D/'truth-private/author-camera-target.json').write_text(json.dumps(priv,indent=2))
q={'protocolSHA':sha(D/'protocol.md'),'neutralSourceQualificationSHA':sha(D/'results/neutral-gauge-qualification.json'),'sourceFBXSHA':m.orig.rawSHA,'sourceAtlasSHA':m.orig.textureSHA,'actualCases':out,'privateEvaluatorTargetLockSHA':sha(D/'truth-private/author-camera-target.json'),'scope':'Only six actual source ordinary RGB images and opacity/foreground qualification; true yaw/author weights/target P private, held not rendered.'}
(D/'observations/observation-lock.json').write_text(json.dumps(q,indent=2));print('obs lock',sha(D/'observations/observation-lock.json'))
