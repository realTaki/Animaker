"""Requalify actual neutral source at final raster gauge before any target observation."""
from ear_model import *
m=EarModel();q=[]
for yaw in [-80,-70,-35,0,35,70,80]:
    r=m.render(m.P,yaw,True);rgb=r['rgb'];ms=observed_masks(rgb);h=ms['contour'];p=ms['stableOpticalPigment']
    # Actual source observation, no native target source morph rendering.
    fn=D/f'results/neutral-{yaw:+d}.png';Image.fromarray(rgb).save(fn)
    clip=bool(h[0].any()or h[-1].any()or h[:,0].any()or h[:,-1].any())
    q.append({'nominalNeutralYaw':yaw,'actualRGBSHA':sha(fn),'foregroundPixels':int(h.sum()),'opticalPigmentPixels':int(p.sum()),'clipped':clip,'actualWinnerAlphaUnder128':r['winnerAlphaUnder128']})
out={'actualSourceFBXSHA':m.orig.rawSHA,'actualSourceAtlasSHA':m.orig.textureSHA,'selectedNativeTriangles':len(m.F),'knownGauge':m.camera(0).describe(),'nativeEarV':len(m.earV),'redROI':RED_ROWS,'neutralActualViews':q,'allNeutralSupport':all(x['opticalPigmentPixels']>=100 and not x['clipped'] and x['actualWinnerAlphaUnder128']==0 for x in q),'scope':'Actual neutral source RGB optical pigment threshold; no author target rendering or camera/shape fitting.'}
(D/'results/neutral-gauge-qualification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
