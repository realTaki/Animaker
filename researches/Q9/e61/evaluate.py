"""Frozen full physical sampled native source-relative assay and ordinary consumer readback."""
from source import *
from quantize import check_lock,verify
from strict_crossing_gate import exact
import time

def vector_error(a,b,scale=1.):
    e=np.linalg.norm(a-b,axis=1)*scale
    return {'RMS':float(np.sqrt(np.mean(e*e))),'P95':float(np.percentile(e,95)),'max':float(e.max()),'maxRawRow':int(e.argmax())}
def norm_error(a,b):
    e=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',a,b),-1,1)))
    return {'RMSDegrees':float(np.sqrt(np.mean(e*e))),'P95Degrees':float(np.percentile(e,95)),'maxDegrees':float(e.max()),'maxRawCornerRow':int(e.argmax())}
def identities(P,F):
    pairs=exact(P,F,np.ones(len(F),bool));p={tuple(map(int,a))for a in pairs};assert len(p)==len(pairs)
    tri=P[F];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    deg=set(map(int,np.flatnonzero(area<=cfg()['thresholds']['degenerateTwiceAreaM2'])))
    return p,deg,float(area.min())
def pairarray(p):return np.asarray(sorted(p),'<i8').reshape(-1,2)
def image_metrics(A,B):
    m=A['mask'][:,:,0]>127;n=B['mask'][:,:,0]>127
    assert np.all((A['mask'][:,:,0]==0)|(A['mask'][:,:,0]==255))and np.all((B['mask'][:,:,0]==0)|(B['mask'][:,:,0]==255))
    assert m.any()and n.any()and (m&n).any()
    delta=abs(A['color'][:,:,:3].astype(float)-B['color'][:,:,:3].astype(float))
    nd=abs(A['normal'][:,:,:3].astype(float)-B['normal'][:,:,:3].astype(float))
    return {'sourceMaskPixels':int(m.sum()),'candidateMaskPixels':int(n.sum()),'maskIntersectionPixels':int((m&n).sum()),'maskUnionPixels':int((m|n).sum()),'maskIoU':float((m&n).sum()/(m|n).sum()),'commonColorRGBMAE255':float(delta[m&n].mean()),'fullColorRGBMAE255':float(delta.mean()),'commonDiagnosticMeshNormalRGBMAE255':float(nd[m&n].mean()),'actualExactRGBPixelFraction':float((delta==0).all(2).mean())}
def actual_loaded_weights(p,arm,raw,outrec):
    # Separate actual standard loader stored type/normalization semantics.
    # For F32 source GLTFLoader normalizes using sequential Javascript vector
    # Manhattan length and reciprocal; compare actual post-load bytes.
    typ={'F32':'<f4','U8':'u1','U16':'<u2'}[arm];a=np.frombuffer(raw,typ).reshape(-1,4)
    md=outrec['actualAttributes']['skinWeight'];assert md['sha256']==H(raw)and md['type']=={'F32':'Float32Array','U8':'Uint8Array','U16':'Uint16Array'}[arm] and md['normalized']==(arm!='F32')and md['count']==len(a)and md['itemSize']==4 and md['byteLength']==len(raw)
    d,b=unpack(p);w,_,_=inspect_layout(d,b,{'F32':5126,'U8':5121,'U16':5123}[arm])
    if arm=='F32':
        W=w.astype(float);s=((W[:,0]+W[:,1])+W[:,2])+W[:,3];expected=(W*(1/s)[:,None]).astype('<f4')
    else:expected=w
    return {'actualLoadedType':md['type'],'actualLoadedBytes':len(raw),'actualLoadedNormalized':md['normalized'],'actualLoadedSHA256':H(raw),'actualSourceStoredWeightSHA256':digest(w),'actualPostLoadExpectedByteExact':np.array_equal(a,expected),'actualFileWeightByteExact':np.array_equal(a,w),'actualLoadedSupportExact':np.array_equal(a>0,w>0),'actualLoadedIntegerSumExact':bool(np.all(a.sum(1,dtype=np.int64)==np.iinfo(a.dtype).max))if arm!='F32'else None}
if __name__=='__main__':
    check_lock('prereg.sha256');check_lock('candidate-freeze.sha256');cfg0=cfg();th=cfg0['thresholds'];start=time.perf_counter();cpu=time.process_time()
    cap=D/'held-render';br=J(cap/'receipt.json');cand=J(D/'candidate-receipt.json');q=J(D/'qualification.json');out=D/'private-evaluation';out.mkdir(exist_ok=False)
    assert len(br['records'])==len(cfg0['roleOrder'])*len(cfg0['armOrder'])*len(cfg0['cases'])==42
    records={x['id']:x for x in br['records']};assert len(records)==42 and set(records)==set(br['actualFrameNPZSHA256'])
    roles={}
    for role in cfg0['roleOrder']:
        source_model,z=source(role)
        paths0={'F32':paths(role)['native'],**{arm:D/'candidates'/f'{role}-{arm}.glb' for arm in ('U8','U16')}}
        models={a:PosedGLB(f)for a,f in paths0.items()};loaded={};case_rows=[]
        src_rec=br['roles'][role+'-F32']
        for arm,p in paths0.items():
            key=role+'-'+arm;rec=br['roles'][key]
            assert S(p)==br['inputSHA256'][key] and rec['actualV']==SIZE[role][0] and rec['actualT']==SIZE[role][2] and rec['actualMeshCount']==1 and rec['actualJointCount']==60 and rec['actualMorphNames']==src_rec['actualMorphNames']and len(rec['actualMorphNames'])==98 and rec['actualClipNames']==src_rec['actualClipNames'] and len(rec['actualClipNames'])==4
            for fld in ('actualIndex','actualMorphAttributes'):assert rec[fld]==src_rec[fld]
            assert {k:v for k,v in rec['actualAttributes'].items()if k!='skinWeight'}=={k:v for k,v in src_rec['actualAttributes'].items()if k!='skinWeight'}
            f=cap/(key+'-loaded-W.bin');assert S(f)==br['actualLoadedWeightSHA256'][key]
            loaded[arm]=actual_loaded_weights(p,arm,f.read_bytes(),rec)
        for c in cfg0['cases']:
            v={};fdata={};time0=time.perf_counter()
            for arm,m in models.items():
                key=role+'-'+arm+'-'+c['id'];rr=records[key];f=cap/(key+'.npz');assert S(f)==br['actualFrameNPZSHA256'][key]and rr['sourceCase']==c and rr['actualCamera']==records[role+'-F32-'+c['id']]['actualCamera']
                frames=np.load(f);fdata[arm]={k:frames[k]for k in frames.files};frames.close()
                raw,P,dup=state(m,z,c);N=posed_normal(m,z,c);native=fdata[arm]['world'];assert native.shape==raw.shape
                err=vector_error(native.astype(float),raw,1000.)
                assert digest(native.astype('<f4'))==rr['actualNativeWorldFloat32SHA256']
                # Raw vertex IDs collapse only by pre-existing author lineage;
                # no approximate spatial merge, all exact physical face IDs.
                ps,dg,minarea=identities(P,z['F']);rows0=pairarray(ps);dg0=np.asarray(sorted(dg),'<i8');nf=out/(key+'.npz');np.savez_compressed(nf,worldPhysical=P,worldRaw=raw,directNormal=N,strictPairs=rows0,degenIDs=dg0)
                v[arm]={'raw':raw,'P':P,'N':N,'pairs':ps,'deg':dg,'record':{'actualRawDuplicatePoseMaxM':dup,'actualDirectVsStockRawWorldMaxMm':err['max'],'actualDirectVsStockRawWorldRMSMm':err['RMS'],'actualDirectWorldSHA256':digest(raw.astype('<f8')),'actualPhysicalWorldSHA256':digest(P.astype('<f8')),'actualDirectMorphedSkinnedCornerNormalSHA256':digest(N.astype('<f8')),'actualStrictOriginalFacePairCount':len(ps),'actualStrictPairIDsSHA256':digest(rows0),'actualDegenerateOriginalFaceCount':len(dg),'actualDegenerateIDsSHA256':digest(dg0),'actualMinTwiceAreaM2':minarea,'actualPrivateGeometryWitnessSHA256':S(nf)}}
            base=v['F32'];rows={}
            for arm,x in v.items():
                a=x['record'];a['actualRawWorldErrorMm']=vector_error(x['raw'],base['raw'],1000);a['actualPhysicalWorldErrorMm']=vector_error(x['P'],base['P'],1000);a['actualDirectCornerNormalError']=norm_error(x['N'],base['N'])
                a['actualSourceRelativeNewPairCount']=len(x['pairs']-base['pairs']);a['actualSourceRelativeLostPairCount']=len(base['pairs']-x['pairs']);a['actualSourceRelativeSharedPairCount']=len(x['pairs']&base['pairs']);a['actualFirstNewOriginalFacePairs']=sorted(x['pairs']-base['pairs'])[:12]
                a['actualSourceRelativeNewDegenerates']=len(x['deg']-base['deg']);a['actualSourceRelativeLostDegenerates']=len(base['deg']-x['deg']);a['actualFirstNewOriginalDegenerateIDs']=sorted(x['deg']-base['deg'])[:12]
                a['actualImage']=image_metrics(fdata['F32'],fdata[arm])
                worst=a['actualPhysicalWorldErrorMm']['maxRawRow'];rv=int(z['first'][worst]);row=z['W'][rv];joint=int(z['j'][rv,int(row.argmax())]);a['actualWorstPhysicalSourceVertexID']=worst;a['actualWorstPhysicalVertexDominantOriginalJointName']=models['F32'].doc['nodes'][models['F32'].doc['skins'][0]['joints'][joint]].get('name')
                rows[arm]=a
            case_rows.append({'case':c,'arms':rows,'actualStateFullDirectAndContactWallSeconds':time.perf_counter()-time0})
            print(role,c['id'],[(arm,round(rows[arm]['actualRawWorldErrorMm']['max'],5),rows[arm]['actualStrictOriginalFacePairCount'],rows[arm]['actualSourceRelativeNewPairCount'])for arm in cfg0['armOrder']],flush=True)
        roles[role]={'actualLoadedWeights':loaded,'actualAllNativeConsumerNonWeightRawAttributesAndMorphsIndexExact':True,'actualCaseRows':case_rows,'actualCandidateStorage':cand['roles'][role],'actualDistinctSourcePhysicalGeometryHashes':len({r['arms']['F32']['actualPhysicalWorldSHA256']for r in case_rows})}
    gates={}
    for arm in ('U8','U16'):
        A=[r['arms'][arm]for v in roles.values()for r in v['actualCaseRows']];baseline=[r['arms']['F32']for v in roles.values()for r in v['actualCaseRows']];storage=[v['actualCandidateStorage'][arm]for v in roles.values()]
        g={'G1 source-layout/metadata/decoded arrays and non-W native sparse/raw payloads exact; exact integer sums and original support':all(x['actualAllNonWeightRawViewsByteExact']and x['actualAllNonWeightDecodedAccessorExact']and x['actualAllOtherMetadataExactApartFromRepackOffsets']and x['actualPositiveSlotsExact']and x['actualIntegerRowsSumExact']and x['actualRawOriginalSourcePhysicalDuplicateRowsExact']for x in storage),
           'G2 native stock loader retains typed normalized integer bytes and support; F32 normalization parity; non-W arrays and all raw world direct parity <=.05mm':all(v['actualAllNativeConsumerNonWeightRawAttributesAndMorphsIndexExact']and v['actualLoadedWeights']['F32']['actualPostLoadExpectedByteExact']and v['actualLoadedWeights'][arm]['actualPostLoadExpectedByteExact']and v['actualLoadedWeights'][arm]['actualLoadedSupportExact']and v['actualLoadedWeights'][arm]['actualLoadedIntegerSumExact']for v in roles.values())and all(r['actualDirectVsStockRawWorldMaxMm']<=th['directVsLoaderMaxMm']for r in A+baseline),
           'G3 full raw and physical P each state RMS<=.2mm p95<=.4mm max<=1mm':all(all(r[k]['RMS']<=th['worldRMSMmPerCase']and r[k]['P95']<=th['worldP95MmPerCase']and r[k]['max']<=th['worldMaxMmPerCase']for k in ('actualRawWorldErrorMm','actualPhysicalWorldErrorMm'))for r in A),
           'G4 morphed skinned corner normal direct angle each state P95<=1deg max<=5deg':all(r['actualDirectCornerNormalError']['P95Degrees']<=th['posedNormalAngleP95DegPerCase']and r['actualDirectCornerNormalError']['maxDegrees']<=th['posedNormalAngleMaxDegPerCase']for r in A),
           'G5 no novel proper strict original physical face pair IDs and no novel degenerate IDs in every state; raw duplicate posed gap<=1e-8m':all(r['actualSourceRelativeNewPairCount']<=th['newStrictPairCount']and r['actualSourceRelativeNewDegenerates']<=th['newDegenerateFaceCount']and r['actualRawDuplicatePoseMaxM']<=th['rawDuplicateMaxM']for r in A)and all(r['actualRawDuplicatePoseMaxM']<=th['rawDuplicateMaxM']for r in baseline),
           'G6 actual common camera mask IoU>=.995 and common original color RGB MAE<=1/255 per state':all(r['actualImage']['maskIoU']>=th['silhouetteIoUMin']and r['actualImage']['commonColorRGBMAE255']<=th['commonColorRGBMAE255Max']for r in A),
           'G7 exact selected logical weight storage reduction (75% U8 or 50% U16) and smaller full native GLB both roles':all(x['actualWeightSavedBytes']*4==(3 if arm=='U8'else 2)*x['actualOriginalWeightBytes']and x['actualWholeSavedBytes']>0 for x in storage)}
        gates[arm]={'gates':g,'passed':sum(g.values()),'total':len(g),'strictPass':all(g.values()),'macroMaxRawWorldMm':max(r['actualRawWorldErrorMm']['max']for r in A),'macroMaxPhysicalWorldMm':max(r['actualPhysicalWorldErrorMm']['max']for r in A),'maxRawWorldP95Mm':max(r['actualRawWorldErrorMm']['P95']for r in A),'newStrictPairOccurrences':sum(r['actualSourceRelativeNewPairCount']for r in A),'newDegenerateOccurrences':sum(r['actualSourceRelativeNewDegenerates']for r in A),'minActualMaskIoU':min(r['actualImage']['maskIoU']for r in A),'maxActualCommonColorRGBMAE255':max(r['actualImage']['commonColorRGBMAE255']for r in A)}
    result={'scope':'Actual author original two CC0 density variants, same full source physical face IDs and raw geometry. F32 vs U8 vs U16 standard WEIGHTS_0 exact support and integer sums. Seven declared sampled native states each role, not continuous collision detection or captured human motion. Absolute contacts may be inherited. No generalized speed/GPU or visual art claim. Stock three GLTFLoader consumer plus separate direct morphed/LBS world and corner normal evaluation; normal render is diagnostic, not original texture/tangent map equivalence. Highheels native shape coefficient not fabricated target.','actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualSourceQualificationSHA256':S(D/'qualification.json'),'actualStockCaptureReceiptSHA256':S(cap/'receipt.json'),'actualWholeNativeSourceRoleStates':len(cfg0['roleOrder'])*len(cfg0['cases']),'actualFullStrictChecksIncludingSourceAndBothPrecisions':len(records),'roles':roles,'perPrecisionGates':gates,'actualDirectAndPhysicalEvaluationWallSeconds':time.perf_counter()-start,'actualDirectAndPhysicalCPUSeconds':time.process_time()-cpu}
    dump(D/'result.json',result);print('GATES',json.dumps(gates,indent=2),flush=True)
