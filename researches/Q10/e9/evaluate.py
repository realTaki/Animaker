"""One prospectively frozen native hard-shadow held comparison. Truth rays evaluator only."""
import json,hashlib,time
from pathlib import Path
from PIL import Image
import numpy as np
from scipy import ndimage as ndi
from native import D,Q,S,prepare,observed,brute_witness,PosedGLB
from shadow_bias import masks
for line in (D/'prereg.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
E=D/'held-render';O=D/'evaluation';O.mkdir(exist_ok=False);cfg=json.load(open(D/'config-held.json'));rec=json.load(open(E/'receipt.json'));assert len(rec['records'])==len(cfg['cases'])==14 and rec['inputSHA256']=={k:v['sha256']for k,v in Q['roles'].items()};assert [x['sourceCase']for x in rec['records']]==[c for role in Q['roles']for c in cfg['cases']if c['role']==role]
def runtime_receivers(a,yy,xx,cam,axes):
    v=a['depth'][yy,xx].astype(float);d=v[:,0]/256+v[:,1]/65536+v[:,2]/16777216+v[:,3]/(255*16777216)
    depth=cam['near']+d*(cam['far']-cam['near']);S=cam['fineResolution'];span=cam['spanM'];p0=np.array(cam['target'])
    p=p0+((xx+.5-S*.5)*span/S)[:,None]*cam['right']+((S*.5-yy-.5)*span/S)[:,None]*cam['up']+(3-depth)[:,None]*cam['towardCamera']
    L=np.array([axes['right'],axes['up'],axes['towardLight']]);p=(p-np.array(axes['target']))@L.T;r=axes['resolution'];p[:,0]=(p[:,0]/axes['spanM']+.5)*r;p[:,1]=(.5-p[:,1]/axes['spanM'])*r
    n=a['normal'][yy,xx,:3].astype(float)/127.5-1;n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-20)
    # stock normal encoded in camera (right/up/towardCamera) axes
    n=(n@np.array([cam['right'],cam['up'],cam['towardCamera']]))@L.T
    return p,n
def pattern(r,mask,shape):
    z=np.zeros(shape,bool);x,y=r[:,:2].astype(int).T;z[y,x]=mask;return z
def inner_edges(mask,domain):
    out=np.zeros(mask.shape,bool)
    for i in [0,1]:
        a,b=[slice(None)]*2,[slice(None)]*2;a[i],b[i]=slice(1,None),slice(None,-1);a,b=tuple(a),tuple(b)
        ab=domain[a]&domain[b];out[a]|=ab&mask[a]&~mask[b];out[b]|=ab&mask[b]&~mask[a]
    return out
def boundary(a,b,domain):
    x=inner_edges(a,domain);y=inner_edges(b,domain)
    if not x.any()or not y.any():return np.array([]),int(x.sum()),int(y.sum())
    z=np.concatenate([ndi.distance_transform_edt(~x)[y],ndi.distance_transform_edt(~y)[x]])
    return z,int(x.sum()),int(y.sum())
def ratio(a,b):return float(a/b)if b else None
rows=[];distances={k:{a:[] for a in ['A','B']}for k in Q['roles']};gbl={k:PosedGLB(v['path'])for k,v in Q['roles'].items()}
for k in rec['records']:
    c=k['sourceCase'];i=c['id'];role=c['role'];source=Q['roles'][role];work=D/'held-private'/i;a=E/(i+'.npz')
    assert S(a)==rec['actualFrameNPZSHA256'][i] and S(source['path'])==source['sha256']
    p=prepare(gbl[role],source,c,k['actualCamera'],c['lightDir'],work)
    a,r,val,truth,hair,support=observed(work,source,k['actualCamera'],a)
    w=brute_witness(work,k['actualCamera'],p,r,val,truth,hair,source)
    assert len(w)>0
    map=np.fromfile(work/'light-depth.bin','<f8').reshape(256,256);xx,yy=r[:,:2].astype(int).T
    # Independent runtime-only inputs: original actual visible packed depth+normal
    # and same fixed native light raster, exclude every direct-ray label from detector.
    pp,nn=runtime_receivers(a,yy,xx,k['actualCamera'],p['actualLightAxes']);t=p['actualLightAxes']['texelM']
    samePZ=np.abs(pp[:,2]-r[:,6]);sameN=(nn*r[:,7:10]).sum(1)
    aa={};preds={};sh=a['owner'].shape[:2];dom=pattern(r,val,sh);trueimg=pattern(r,val&truth,sh);hairimg=pattern(r,val&hair,sh)
    # Source output draws same actual standard material with the same light, only
    # switches those qualified skin pixels to the actual ordinary ambient-only render.
    ofg=a['owner'][:,:,0].astype(int)+256*a['owner'][:,:,1].astype(int)
    guards={'actualGBufferAllKnownOwner':set(np.unique(ofg))<=({0}|{u['ownerID']for u in source['actualSemanticGroups']}),'actualGBufferBackgroundAmbientAndOrdinaryExact':bool(np.array_equal(a['color'][ofg==0],a['ambient'][ofg==0])),'actualVisibleNativeColorChangedByLightPx':int(np.any(a['color'][:,:,:3]!=a['ambient'][:,:,:3],axis=-1).sum()),'actualNativeMorphRowsApplied':k['actualNativeMorphRowsApplied'],'actualNativeActiveMorphMeshes':k['actualActiveMorphMeshes'],'actualReceiverGBufferDepthDifferenceMMP95':float(np.percentile(samePZ[val],95)*1000),'actualReceiverGBufferNormalDotP05':float(np.percentile(sameN[val],5)),'actualDirectBruteAllMatch':all(x['exactShadowMatch']and x['actualSourceOwnerMatch']and(x['actualRayHitDepthDeltaMm']is None or x['actualRayHitDepthDeltaMm']<=.0001)for x in w)}
    for arm in ['A','B']:
        t0=time.perf_counter();pred,inside,delta,facing=masks(map,pp,nn,t,arm);tm=time.perf_counter()-t0
        assert np.all(inside[val])
        z=pattern(r,val&pred,sh);preds[arm]=z
        tp=int((val&pred&truth).sum());fp=int((val&pred&~truth).sum());fn=int((val&~pred&truth).sum());tn=int((val&~pred&~truth).sum());hFN=int((val&hair&~pred).sum());ht=int((val&hair).sum())
        bd,x,y=boundary(trueimg,z,dom);distances[role][arm].append(bd)
        rgb=a['color'].copy();rgb[z]=a['ambient'][z]
        aa[arm]={'actualTruePositive':tp,'actualFalsePositiveAcneOrBoundary':fp,'actualFalseNegativeLeak':fn,'actualTrueNegative':tn,'actualHairTruePx':ht,'actualHairLeakPx':hFN,'actualAllRecall':ratio(tp,tp+fn),'actualPrecision':ratio(tp,tp+fp),'actualHairRecall':ratio(ht-hFN,ht),'actualMaskIoU':ratio(tp,tp+fp+fn),'actualBoundarySymmetricP95FinePx':float(np.percentile(bd,95))if len(bd)else None,'actualBoundarySamples':int(len(bd)),'actualTrueBoundaryPx':x,'actualPredBoundaryPx':y,'actualRuntimeDetectorWallSeconds':tm,'actualReceiverPlaneCorrectionPxCount':int((val&(abs(delta)>0)).sum()),'actualReceiverPlaneFallbackPxCount':int((val&~facing).sum()),'actualReceiverPlaneCorrectionMMMinMax':[float(delta[val].min()*1000),float(delta[val].max()*1000)],'actualOrdinarySourceOutsideAppliedShadowExact':bool(np.array_equal(rgb[~z],a['color'][~z])),'actualOrdinaryAmbientInsideAppliedShadowExact':bool(np.array_equal(rgb[z],a['ambient'][z]))}
        Image.fromarray(rgb).resize((320,320),Image.Resampling.LANCZOS).save(O/f'{i}-{arm}.png')
    direct=a['color'].copy();direct[trueimg]=a['ambient'][trueimg]
    Image.fromarray(a['color']).resize((320,320),Image.Resampling.LANCZOS).save(O/f'{i}-native.png')
    Image.fromarray(direct).resize((320,320),Image.Resampling.LANCZOS).save(O/f'{i}-true.png')
    # Actual source-receiver diagnostic: neutral grey unqualified, warm lit, violet true hair cast, blue other.
    color=np.zeros(sh+(3,),np.uint8)+243;color[dom]=[237,204,156];color[trueimg]=[125,156,203];color[hairimg]=[111,73,163]
    Image.fromarray(color).resize((320,320),Image.Resampling.NEAREST).save(O/f'{i}-truth-mask.png')
    for arm in ['A','B']:
        col=np.zeros(sh+(3,),np.uint8)+243;col[dom]=[224,230,229];z=preds[arm];col[trueimg&z]=[104,130,169];col[z&~trueimg]=[219,99,84];col[trueimg&~z]=[59,192,164]
        Image.fromarray(col).resize((320,320),Image.Resampling.NEAREST).save(O/f'{i}-{arm}-error.png')
    np.savez_compressed(O/f'{i}-private-mask.npz',domain=dom,truth=trueimg,hairTruth=hairimg,A=preds['A'],B=preds['B'])
    row={'id':i,'role':role,'actualCase':c,'actualSourceGBufferNPZSHA256':rec['actualFrameNPZSHA256'][i],'actualNativeGeometry':p,'actualObservedReceiverSupport':support,'actualGBufferAndTruthGuards':guards,'actualIndependentBruteRayWitnesses':w,'arms':aa};rows.append(row)
    print(i,'support=',support['actualQualifiedVisibleFacingPx'],'hair=',support['actualDirectHairOwnedShadowPx'],'A/B FP',aa['A']['actualFalsePositiveAcneOrBoundary'],aa['B']['actualFalsePositiveAcneOrBoundary'],'FN',aa['A']['actualFalseNegativeLeak'],aa['B']['actualFalseNegativeLeak'],'edge',aa['A']['actualBoundarySymmetricP95FinePx'],aa['B']['actualBoundarySymmetricP95FinePx'],flush=True)
def aggregate(rr,role,arm):
    z=[x['arms'][arm]for x in rr];keys=['actualTruePositive','actualFalsePositiveAcneOrBoundary','actualFalseNegativeLeak','actualTrueNegative','actualHairTruePx','actualHairLeakPx'];m={k:sum(x[k]for x in z)for k in keys};tp=m['actualTruePositive'];fp=m['actualFalsePositiveAcneOrBoundary'];fn=m['actualFalseNegativeLeak'];ht=m['actualHairTruePx'];m.update(actualAllRecall=ratio(tp,tp+fn),actualPrecision=ratio(tp,tp+fp),actualHairRecall=ratio(ht-m['actualHairLeakPx'],ht),actualMaskIoU=ratio(tp,tp+fp+fn),actualMedianDetectorWallSeconds=float(np.median([x['actualRuntimeDetectorWallSeconds']for x in z])))
    d=np.concatenate(distances[role][arm])if role!='pooled' else np.concatenate([d for k in distances.values()for d in k[arm]])
    m['actualBoundarySymmetricP95FinePx']=float(np.percentile(d,95))if len(d)else None
    return m
roles={k:{a:aggregate([x for x in rows if x['role']==k],k,a)for a in ['A','B']}for k in Q['roles']};tot={a:aggregate(rows,'pooled',a)for a in ['A','B']};A=tot['A'];B=tot['B']
gates={
'G1_actualNativeAlignmentAndRayTruth':all(x['actualObservedReceiverSupport']['actualNativeAlignedRatio']>=.99 and x['actualObservedReceiverSupport']['actualQualifiedVisibleFacingPx']>=100 and x['actualObservedReceiverSupport']['actualDirectUnshadowedPx']>=100 and x['actualGBufferAndTruthGuards']['actualDirectBruteAllMatch'] and x['actualGBufferAndTruthGuards']['actualGBufferAllKnownOwner'] and x['actualGBufferAndTruthGuards']['actualGBufferBackgroundAmbientAndOrdinaryExact'] and x['actualGBufferAndTruthGuards']['actualReceiverGBufferNormalDotP05']>=.97 for x in rows)and all(z['A']['actualHairTruePx']>=1000 for z in roles.values()),
'G2_falseShadowReduction30Pct':A['actualFalsePositiveAcneOrBoundary']>0 and B['actualFalsePositiveAcneOrBoundary']<=.70*A['actualFalsePositiveAcneOrBoundary'] and all(z['B']['actualFalsePositiveAcneOrBoundary']<=z['A']['actualFalsePositiveAcneOrBoundary']for z in roles.values()),
'G3_hairShadowLeakNoninferior':B['actualHairRecall']>=A['actualHairRecall']-.015 and all(z['B']['actualHairRecall']>=z['A']['actualHairRecall']-.02 for z in roles.values()),
'G4_allShadowRecallPrecisionAbsolute':B['actualAllRecall']>=.9 and B['actualPrecision']>=.9 and all(z['B']['actualAllRecall']>=.9 and z['B']['actualPrecision']>=.9 for z in roles.values()),
'G5_allShadowRecallNoninferior':B['actualAllRecall']>=A['actualAllRecall']-.015 and all(z['B']['actualAllRecall']>=z['A']['actualAllRecall']-.02 for z in roles.values()),
'G6_shadowBoundary':B['actualBoundarySymmetricP95FinePx']<=5 and B['actualBoundarySymmetricP95FinePx']<=A['actualBoundarySymmetricP95FinePx']+.5 and all(z['B']['actualBoundarySymmetricP95FinePx']<=z['A']['actualBoundarySymmetricP95FinePx']+1 for z in roles.values()),
'G7_compositeMaterialAndSourceExact':all(z['actualOrdinarySourceOutsideAppliedShadowExact']and z['actualOrdinaryAmbientInsideAppliedShadowExact']for x in rows for z in x['arms'].values())}
assert all(isinstance(v,bool)for v in gates.values())
res={'scope':'Known actual native opaque renderer, directional hard shadow on qualified visible face skin only. Independent source physical ray label is evaluator only. Shared actual 256² light raster all source opaque geometric two-sided casters, runtime receiver position/normal only actual Gbuffer. A/B output actual ordinary RGB with actual ambient-only native RGB on applied shadow pixels; no geometry, material, artist or whole renderer acceptance.','actualPreregSHA256':S(D/'prereg.sha256'),'actualRestQualificationSHA256':S(D/'qualification.json'),'actualHeldCaptureSHA256':S(E/'receipt.json'),'actualCaptureWallSeconds':rec['wallSeconds'],'results':rows,'roles':roles,'aggregate':tot,'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
(O/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print('TOTAL',tot,'GATES',gates,flush=True)
