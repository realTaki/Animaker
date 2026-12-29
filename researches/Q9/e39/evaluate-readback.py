"""Predeclared actual score, no post-held retune."""
from pathlib import Path
import json
import numpy as np
from glb import S,SOURCE
D=Path(__file__).parent
def J(p):return json.load(open(D/p))
def iou(a,b):return float((a&b).sum()/max((a|b).sum(),1))
def image_metrics(x,y):
    m=(x['owner'][...,:3]!=0).any(2);n=(y['owner'][...,:3]!=0).any(2);u=m|n
    e=np.abs(x['color'][...,:3].astype(float)-y['color'][...,:3].astype(float))
    return {'nativeForegroundUnionPixelCount':int(u.sum()),'nativeForegroundIoU':iou(m,n),'foregroundUnionRGBMAE255':float(e[u].mean()),'fullImageRGBMAE255':float(e.mean()),'ownerPixelExactFractionInUnion':float(np.mean(np.all(x['owner'][u]==y['owner'][u],axis=1)))}
if __name__=='__main__':
    for l in (D/'prereg.sha256').read_text().splitlines():
        h,p=l.split(maxsplit=1);assert S(D/p)==h
    cfg=J('config.json');q=J('qualification.json');c=J('candidate-receipt.json');g=J('geometry-result.json');r=J('held-render/receipt.json');assert g['actualCandidateReceiptSHA256']==S(D/'candidate-receipt.json')
    assert len(r['records'])==24
    assert len({z['id']for z in r['records']})==24 and set(r['actualFrameNPZSHA256'])=={z['id']for z in r['records']}
    images={};summary={};gates={}
    for role,s in SOURCE.items():
        a=g['roles'][role]['actualHeldAggregate'];b=a['B'];src=c['roles'][role]
        for arm in ('Source','A','B'):
            assert r['inputSHA256'][role+'-'+arm]==(s['sha256']if arm=='Source'else src[arm]['actualCandidateSHA256'])
        dg=g['roles'][role]['actualIndependentRawReadback'];assert all(v['actualAllSourceNoneditedArrayBytesAndDescriptorsExact']for v in dg.values())
        ratio={x:src[x]['actualRetainedSelectedKeyPayloadBytes']/src[x]['actualOriginalSelectedKeyPayloadBytes']for x in ('A','B')}
        summary[role]={'actualNativeKeysPerSelectedChannel':[q['roles'][role]['originalKeysPerEligibleChannel'],q['roles'][role]['fixedRetainedKeysPerEligibleChannel']],'actualSelectedKeyPayloadRatios':ratio,'actualTotalFileBytes':{'Source':src['A']['actualSourceFileBytes'],'A':src['A']['actualCandidateFileBytes'],'B':src['B']['actualCandidateFileBytes']},'heldGeometry':{x:{k:v for k,v in z.items()if k!='perPartMm'}for x,z in a.items()},'perPartWorstP95RegressionMm':max(v['P95']-a['A']['perPartMm'][n]['P95']for n,v in b['perPartMm'].items()),'peakActualLocalNativePartMm':max((v['max'],n)for n,v in b['perPartMm'].items())}
        images[role]=[]
        for i in cfg['renderHeldIndices']:
            ids={arm:f'{role}-{arm}-h{i:02}'for arm in ['Source','A','B']}
            x={arm:np.load(D/'held-render'/f'{z}.npz')for arm,z in ids.items()}
            rows={arm:next(z for z in r['records']if z['id']==name)for arm,name in ids.items()}
            assert all(row['actualCamera']==rows['Source']['actualCamera']for row in rows.values())
            parity={}
            for arm,z in ids.items():
                assert S(D/'held-render'/f'{z}.npz')==r['actualFrameNPZSHA256'][z]
                v=np.load(D/'private-geometry'/f'{z}-world.npy')
                assert v.shape==x[arm]['world'].shape
                diff=np.linalg.norm(v.astype(float)-x[arm]['world'].astype(float),axis=1)*1000
                parity[arm]=float(diff.max())
            images[role].append({'heldIndex':i,'actualThreeVsIndependentDirectNativeWorldMaxMm':parity,'measured':{arm:image_metrics(x['Source'],x[arm])for arm in ('A','B')}})
    def gate(name,rows):gates[name]={'passed':all(rows.values()),'byRole':rows}
    gate('G1 exact native raw/selected bytes, same fixed count, endpoints', {r:all(x['actualSelectedRawKeyBytesExact']and x['actualAllOtherNativeJsonExactExceptBufferOffsetsAndSelectedCountsMinMax']and x['actualAllSourceClipBindingsInterpolationAndEndpointsExact']for x in g['roles'][r]['actualIndependentRawReadback'].values())and all(v<=1e-9 for x in g['roles'][r]['actualEndpointWholeWorldMaxMm']for v in x.values())and (z['actualSelectedKeyPayloadRatios']['A']==z['actualSelectedKeyPayloadRatios']['B']) for r,z in summary.items()})
    gate('G2 B held world P95 <=80% A and every native part P95 regression <=0.1mm', {r:z['heldGeometry']['B']['worldPositionErrorMm']['P95']<=.8*z['heldGeometry']['A']['worldPositionErrorMm']['P95']and z['perPartWorstP95RegressionMm']<=.1 for r,z in summary.items()})
    gate('G3 B held whole world P95 <=1mm and all native local max <=5mm',{r:z['heldGeometry']['B']['worldPositionErrorMm']['P95']<=1 and z['peakActualLocalNativePartMm'][0]<=5 for r,z in summary.items()})
    gate('G4 B central velocity P95 <=1.05 A and <=50mm/s',{r:z['heldGeometry']['B']['worldVelocityErrorMmPerSecond']['P95']<=min(1.05*z['heldGeometry']['A']['worldVelocityErrorMmPerSecond']['P95'],50)for r,z in summary.items()})
    gate('G5 B held native animated rotation max <=1deg and translation max <=0.5mm',{r:z['heldGeometry']['B']['peakNativeRotationErrorDegrees']<=1 and z['heldGeometry']['B']['peakNativeTranslationErrorMm']<=.5 for r,z in summary.items()})
    gate('G6 B zero newly crossing exact original paired face IDs in fixed sampled contact domains',{r:z['heldGeometry']['B']['newExactSourceStateContactPairOccurrences']==0 for r,z in summary.items()})
    gate('G7 actual all native ordinary consumer/direct evaluator parity <=0.05mm, B foreground IoU >=.995 and union RGB MAE <=4/255', {r:all(max(x['actualThreeVsIndependentDirectNativeWorldMaxMm'].values())<=.05 and x['measured']['B']['nativeForegroundIoU']>=.995 and x['measured']['B']['foregroundUnionRGBMAE255']<=4 for x in v)for r,v in images.items()})
    gate('G8 equal selected actual payload reduction >=48%, both files smaller than exact source',{r:all(1-k>=.48 for k in z['actualSelectedKeyPayloadRatios'].values())and max(z['actualTotalFileBytes']['A'],z['actualTotalFileBytes']['B'])<z['actualTotalFileBytes']['Source']for r,z in summary.items()})
    result={'scope':'Native key-budget selection on actual user-owned authored clips, not motion capture/retargeting, no loop repair or curve invention. Selected per-channel count equal rounded ceil(50%). Actual unseen-between-keys subframes, whole native world and selected contact states; no all-motion guarantee. Ordinary native image and world consumer parity measured independently; full file size is separate from selected animation streams.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualGeometryResultSHA256':S(D/'geometry-result.json'),'actualConsumerReceiptSHA256':S(D/'held-render/receipt.json'),'roles':summary,'actualHeldImages':images,'actualOrdinaryConsumerRoles':r['roles'],'gates':gates,'passed':sum(z['passed']for z in gates.values()),'total':len(gates),'strictPass':all(z['passed']for z in gates.values())}
    (D/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for role,z in summary.items():
      print(role,{a: [v['worldPositionErrorMm']['P95'],v['worldPositionErrorMm']['max'],v['worldVelocityErrorMmPerSecond']['P95'],v['peakNativeRotationErrorDegrees'],v['peakNativeTranslationErrorMm'],v['newExactSourceStateContactPairOccurrences']]for a,v in z['heldGeometry'].items()},z['perPartWorstP95RegressionMm'],z['actualTotalFileBytes'],[(x['heldIndex'],x['actualThreeVsIndependentDirectNativeWorldMaxMm'],x['measured']['B'])for x in images[role]])
    print('GATES',gates,result['passed'],result['total'])
