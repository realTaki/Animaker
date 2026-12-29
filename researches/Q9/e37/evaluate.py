"""One frozen matched physical/ordinary native paired shell LOD comparison."""
from source import *
from scipy.ndimage import distance_transform_edt,binary_erosion
from pathlib import Path
import json,numpy as np
D=Path(__file__).parent;J=lambda p:json.load(open(D/p))
for line in (D/'prereg.sha256').read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
cr=J('candidate-receipt.json');g=J('geometry-result.json');c=J('held-render/receipt.json');q=J('qualification.json');cfg=J('config.json')
assert cr['actualSourceSHA256']==S(SRC)==EXPECT and g['actualCandidateReceiptSHA256']==S(D/'candidate-receipt.json')
assert c['inputSHA256']['Source']==EXPECT
for a in ['A','B']:assert S(D/'candidates'/f'{a}.glb')==c['inputSHA256'][a]==cr['arms'][a]['actualCandidateSHA256']
for k,h in c['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{k}.npz')==h
assert len(c['records'])==3*len(cfg['cases'])==18
def mask(z):
    v=z['owner'];x=v[:,:,0].astype(int)+256*v[:,:,1].astype(int);return np.isin(x,[268,305]),x
def cal(a,b):
    i=(a&b).sum();u=(a|b).sum();x=a&~binary_erosion(a);y=b&~binary_erosion(b);bd=np.concatenate([distance_transform_edt(~x)[y],distance_transform_edt(~y)[x]])if x.any()and y.any()else np.array([])
    return {'actualSourceMaskPixels':int(a.sum()),'actualCandidateMaskPixels':int(b.sum()),'actualIoU':float(i/u)if u else None,'actualSymmetricBoundaryP95Px':float(np.percentile(bd,95))if len(bd)else None,'actualSourceMissedPixels':int((a&~b).sum()),'actualCandidateExtraPixels':int((b&~a).sum())}
rows=[]
for case in cfg['cases']:
    z={a:next(x for x in c['records']if x['arm']==a and x['sourceCase']==case)for a in ['Source','A','B']}
    frames={a:np.load(D/'held-render'/f'{x["id"]}.npz')for a,x in z.items()};src,sid=mask(frames['Source']);assert src.sum()>1000
    r={'actualCase':case,'actualAllMatchedCamera':all(z['Source']['actualCamera']==z[a]['actualCamera']for a in ['A','B']),'arms':{}}
    for a in ['A','B']:
        m,mi=mask(frames[a]);r['arms'][a]=cal(src,m)
        r['arms'][a]['actualBootVisibleOwnerIoUBySide']={side:cal(sid==i,mi==i)for side,i in [('l',268),('r',305)]if (sid==i).sum()>=100}
    rows.append(r)
    print(case['id'],r['arms']['A']['actualIoU'],r['arms']['B']['actualIoU'],flush=True)
agg=g['actualHeldPooledP95MM'];A=agg['A'];B=agg['B']
rs=g['actualCases'];Bstates=[z['arms']['B']for x in rs for z in x['sides'].values()]
Astates=[z['arms']['A']for x in rs for z in x['sides'].values()]
meta=c['roles'];src=c['roles']['Source'];assert all(meta[a]['actualMeshCount']==src['actualMeshCount']and meta[a]['actualClipNames']==src['actualClipNames']for a in ['A','B'])
gates={
'G1_exactSourceOutsideRetainedAndMatchedBudget':q['qualified'] and all(v['actualAllOutsideRoleMeshAttributeAndSourceNodeAnimationSkinMaterialTextureExact']for v in g['actualExactSourceReadback'].values())and all(max(x['actualAllOutsideVertexMaxAbsErrorM'].values())<=1e-10 for x in rs) and all(z['actualRetainedNativePosedMaxAbsM']<=1e-10 for z in Astates+Bstates) and all(meta[a]['actualT']==src['actualT']-2*(10192-2600)and sorted(x[2]for x in meta[a]['actualBoots'])==[2600,2600]and sorted(x[1]for x in meta[a]['actualBoots'])==[1458,1458]for a in ['A','B']),
'G2_closedOrientedPairedTopologyAndNativeSeams':all(z['actualClosure']['boundaryEdges']==z['actualClosure']['nonmanifoldEdges']==z['actualClosure']['orientationUnbalancedEdges']==0 and z['actualClosure']['Euler']==0 for v in g['actualExactSourceReadback'].values()for z in v['actualBoots'].values())and all(z['actualNativePhysicalSeamCopyMaxM']<=1e-7 and z['actualFaceQuality']['actualDegenerateAllNativeFaces']==0 and z['actualFaceQuality']['actualNonpositiveOuterGapFacingFaces']==0 for z in Bstates),
'G3_surfaceSourceHeldNoninferiorAndAbsolute':B['pooled']['surface']<=3 and B['pooled']['surface']<=1.10*A['pooled']['surface'] and all(B[s]['surface']<=A[s]['surface']+.5 for s in SIDES),
'G4_pairedGapVectorImprovement10PctAndAbsolute':A['pooled']['gap']>0 and B['pooled']['gap']<=.90*A['pooled']['gap']and all(B[s]['gap']<=A[s]['gap']+.10 and B[s]['mag']<=.35 for s in SIDES),
'G5_noNewSignedWallCollapse':all(z['actualNewCandidateSignedGapBelowHalfMm']==0 and z['actualCandidateSignedNonpositiveGap']==0 for z in Bstates),
'G6_strictNoCandidateSelfOrNewOriginalContextFaceOrBootCross':all(z['actualSourceRelativeStrictSelfCount']==0 and z['actualNewOriginalContextFaceIDs']==0 for z in Bstates)and all(x['actualCrossBootPairs']['B']==0 for x in rs),
'G7_actualNativeVisibleBootSilhouetteNoninferior':all(x['actualAllMatchedCamera'] and x['arms']['B']['actualIoU']>=.97 and x['arms']['B']['actualIoU']>=x['arms']['A']['actualIoU']-.005 for x in rows)and np.mean([x['arms']['B']['actualIoU']for x in rows])>=np.mean([x['arms']['A']['actualIoU']for x in rows])-.005}
gates={k:bool(v)for k,v in gates.items()}
res={'scope':'Actual fully known native hollow paired-shell LOD. Original source full upper on both boots; all other original geometry/rig/material preserved. Same candidate topology/budget, shared within each paired wall station roster. Native true held clips and direct actual source physical/reference image. Fixed-context original face ID nonincrease is not target/source pair identity. No RGB or inferred cavity/whole footwear or artist claim.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualCandidateSHA256Receipt':S(D/'candidate-receipt.json'),'actualGeometryResultSHA256':S(D/'geometry-result.json'),'actualConsumerCaptureSHA256':S(D/'held-render/receipt.json'),'actualHeldPooledP95MM':agg,'actualOrdinaryConsumerRoles':meta,'actualConsumerCaptureSeconds':c['wallSeconds'],'actualImageCases':rows,'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
(D/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print('TOTAL',agg,'GATES',gates,flush=True)
