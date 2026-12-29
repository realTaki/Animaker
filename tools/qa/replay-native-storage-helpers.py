"""Reproduce exact optional Q9/e41 and e51 storage bytes and verify native evidence.

Supply the original authorized private study directories, existing separately
executed native readback directories, and exact original source models. Each
invocation creates a new private output directory, recomputes candidate bytes
via both qualified APIs, and reads the explicit capture directories. It does
not claim to recapture pixels just by opening a saved receipt. Only the
aggregate JSON result is shareable. See base/qa/native-sparse-morph.md and
native-index-width.md for source qualification and actual recapture stages.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rawsha(x):
    return hashlib.sha256(x).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def locked(d, entries):
    for name, digest in entries.items():
        require(sha(d/name)==digest, 'Historical identity mismatch: '+name)


def excluded(d, names):
    return {k:v for k,v in d.items() if k not in names}


INDEX = {
    'candidate-freeze.sha256':'1542c812ccd813abb760ea2cd1179ca0e4b5d4496fa663cf13ad7dcfa123ded1',
    'prereg.sha256':'4d67a5ed3a772c4aef7a344ac39dff4912d27dc266203ff0c30be9e4780b2043',
    'candidate-receipt.json':'953c417ff8dffa79a419693fbe25e0b0b60bdba68ae55d016632fdb8ddaed7f7',
    'qualification.json':'24611068d8a4763178c44168b2414f1acbf2de1f6de3a652d7d43480a7349ea4',
    'source_qualified.py':'e3e6a0970e9002fc4ce53269ba979d342cd4836820ab39fda6af30121aca3bda',
    'independent.py':'69247089f09c5ffeb5ec8574922dbac905fb55e4e0551f73fff6816d44e57d7e',
    'validate.py':'e2b69de22b4a7302bd3f72181573f658b8364de735f42ea3bd38f6a042a2b15c',
    'capture.py':'33a7aafd1673675e04b6746f0f058926c0f7c41ebc8b7a2aed89a02fcd54590b',
    'viewer.bundle.js':'9b67deef7372e1d830cdd84c6383d0f697b683d3d0fca46a8da692cf644fdb77',
    'config.json':'af5d70a46c2b7c022a4392e72fc014fb9d979a41331bc698292e7a04ff16f481',
    'independent-native.json':'89330f99c70f6861c1d657c5169a5f947e8e1c63a09c14594b6566a5ffc5c8bd',
    'official-validation/receipt.json':'6e05c24b639f15f7b6843d240a52ed8608c7e179667c716735203ff3047e8449',
    'held-render/receipt.json':'9de6467b93831f0c2e677d377f89fbede294200b440d50c5a94b6b952e095fd8',
    'handoff/SHA256SUMS':'7ee57b40bc31da8173a90faa1992fd54c47bd106037aa5dc21dd82544cd1b9ec',
}
SPARSE = {
    'common.py':'40c5ab405e857747871a03b00be4437b8889ebe608907c1454f40ced991ec1d9',
    'evaluate_native.py':'78cb1c005e515212831e4033cf8b54993e87d79e695e3cffc4dd7b799f5d2efc',
    'stock_build.py':'2945dc556fd9bbcc6e7f2c68f1662428a22eee829b7c2abd200f30ed55cbc73a',
    'stock_cdp.py':'a21274251b01ce9452e6508f310776fe9085ab4367cddef6dbaf83e913d95dc1',
    'stock-bundle.js':'608378d9d303b439f2b6ade845aa82341524fc13d56e99daaa989843333fbf43',
    'actual-source-expression-roster.json':'bc71639735bf0f06621ee91bbd2ac52597db9dbc341d5e1ef24e7ad3a44fd5e2',
    'actual-cpu-pose-normal-receipt.json':'7bd93827f00c1b69de702a64c6b0e7d44960ae0a428859d6e70745e40acc123f',
    'stock-native-receipt.json':'e8f70d7c3b9017139a2b3e592485739a36edca7d7ba84346f9bcee9627359610',
    'native-repack-receipt.json':'1b540b972ec5152b7ce190503cca7e404a082852c0abbce548b9e5912a559001',
    'exact-native-array-and-view-identity.json':'60f0a8e3d4efb79ae991c6e89c45b6e7400400cc5c38d922dab1fb867ac4ba6a',
    'handoff.sha256':'8aa1f028cb831edec701c1dac78eb9da8a77430ab055af503903cd28c34803d0',
}
SOURCE = {
    'Pilot':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede',
    'Willow':'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751',
}


def compare_index(a, sources):
    from native_index_width import compact_native_index_width, write_native_index_width
    s=a.index_study; q=a.index_readback
    locked(s, INDEX)
    d=a.output/'index';d.mkdir()
    old=read(s/'candidate-receipt.json')['roles']; receipts={}
    for role,path in sources.items():
        r=old[role]; out,receipt=compact_native_index_width(path.read_bytes())
        target=d/(role+'.glb')
        w=write_native_index_width(path,target)
        require(w==receipt and target.read_bytes()==out,'Streaming/pure API mismatch')
        require(receipt['sourceSHA256']==SOURCE[role]==r['actualSourceSHA256'] and
                receipt['candidateSHA256']==r['actualCandidateSHA256']==sha(s/'candidates'/(role+'.glb'))==
                sha(q/'candidates'/(role+'.glb')),'Actual native input/output identity mismatch')
        require(receipt['selectedLogicalByteSavings']==r['actualTheoreticalIndexByteSavings'] and
                sum(x['actualCount'] for x in receipt['selectedStreams'])==r['actualSelectedIndexCount'],
                'Selected index count/savings mismatch')
        receipts[role]=receipt
    require(sum(len(x['selectedStreams']) for x in receipts.values())==7,'Unexpected stream roster')
    oldproof=read(s/'independent-native.json');newproof=read(q/'independent-native.json')
    require(excluded(oldproof,('roles',))==excluded(newproof,('roles',)),'Direct proof identity mismatch')
    poses=[]
    for role in sources:
        oo=oldproof['roles'][role];nn=newproof['roles'][role]
        require(excluded(oo,('actualWallSeconds',))==excluded(nn,('actualWallSeconds',)),
                'Actual independent native pose and payload parity failed')
        for row in nn['actualPoses']:
            require(row['actualAllOriginalWorldCoordinatesAndTrianglesNumericExact'] and
                    row['actualStrictPhysicalPairPredicateInputExactlySame'],'Exact physical input mismatch')
            poses.append({'role':role,'state':row['actualCase']['id'],'actualRawV':row['actualNativeRawV'],
                          'actualT':row['actualNativeT'],'worldSHA256':row['actualNativePoseWorldFloat64SHA256BothExact'],
                          'faceOrderSHA256':row['actualOriginalPhysicalFaceOrderSHA256BothExact']})
    require(len(poses)==14,'Unexpected independent pose roster')
    ov=read(s/'official-validation/receipt.json');nv=read(q/'official-validation/receipt.json')
    require(excluded(ov,('roles',))==excluded(nv,('roles',)) and
            nv['actualOfficialBinarySHA256']=='776889c27ea298201d4336179a9a66ac2ebb4cedee2e311b1b142858ee0823ed',
            'Official strict validator identity mismatch')
    validator=[]
    for role in sources:
        norms=[]
        for arm in ('A','B'):
            z=nv['roles'][role][arm];o=ov['roles'][role][arm]
            nonresult=('actualReport','actualOriginalReportSHA256','actualWallSeconds')
            require(excluded(z,nonresult)==excluded(o,nonresult),'Validator actual input/exit mismatch')
            for base,record in ((s,o),(q,z)):
                require(sha(base/'official-validation'/f'{role}-{arm}.json')==record['actualOriginalReportSHA256'],
                        'Official original report hash mismatch')
                require(read(base/'official-validation'/f'{role}-{arm}.json')==record['actualReport'],'Official report content mismatch')
            norm=excluded(z['actualReport'],('input','executionTimeMs'))
            require(norm==excluded(o['actualReport'],('input','executionTimeMs')),'Official strict report changed')
            errs=[r['code'] for r in norm['diagnostics'] if r['severity']=='error']
            require(not norm['valid'] and len(errs)=={'Pilot':9,'Willow':35}[role],
                    'Original strict error roster changed')
            norms.append(norm)
            validator.append({'role':role,'arm':arm,'returnCode':z['actualReturncode'],
                              'valid':norm['valid'],'errors':len(errs),'errorCodes':{k:errs.count(k) for k in sorted(set(errs))},
                              'fullDiagnosticParityExceptInputAndTime':True})
        require(norms[0]==norms[1],'Original and candidate strict reports differ')
    oo=read(s/'held-render/receipt.json');nn=read(q/'held-render/receipt.json')
    require(excluded(oo,('roles','records','parseTimings','wallSeconds'))==
            excluded(nn,('roles','records','parseTimings','wallSeconds')),'Actual render roster/input identity mismatch')
    for role,v in nn['roles'].items():
        require(excluded(v,('actualQualityParseMilliseconds',))==
                excluded(oo['roles'][role],('actualQualityParseMilliseconds',)),'Actual loaded mesh metadata mismatch')
    renders=[]
    require(len(oo['records'])==len(nn['records'])==28,'Unexpected stock frame roster')
    for x,y in zip(nn['records'],oo['records']):
        require(excluded(x,('actualRenderMilliseconds',))==excluded(y,('actualRenderMilliseconds',)),'Stock actual frame receipt mismatch')
        ident=x['id']
        for base,record in ((s,oo),(q,nn)):
            require(sha(base/'held-render'/f'{ident}.npz')==record['actualFrameNPZSHA256'][ident],'Actual frame payload hash changed')
        with np.load(s/'held-render'/f'{ident}.npz',allow_pickle=False) as f, np.load(q/'held-render'/f'{ident}.npz',allow_pickle=False) as g:
            require(f.files==g.files and all(np.array_equal(f[k],g[k]) for k in f.files),'Actual independent frame arrays differ')
        renders.append({'id':ident,'colorSHA256':x['actualGBufferHashes']['color'],
                        'worldSHA256':x['actualPoseWorldFloat32SHA256'],'historicalAndSuppliedFrameArraysExact':True})
    rr={x['id']:x for x in renders}
    for ident,x in rr.items():
        if '-A-' in ident:
            b=rr[ident.replace('-A-','-B-',1)]
            require((x['colorSHA256'],x['worldSHA256'])==(b['colorSHA256'],b['worldSHA256']),
                    'Native candidate paired RGBA/world mismatch')
    return {'scope':'Storage only, no mesh simplification. Exact posed P/I prove identical deterministic geometry-predicate inputs, not a rerun of crossing or absolute safety. Existing original strict validator remains invalid.',
            'historicalLocks':INDEX,'freshCandidateReceipts':receipts,'directPoses':poses,'official':validator,
            'ordinaryFrames':renders,'suppliedReadbackReceiptSHA256':{p:sha(q/p) for p in ('independent-native.json','official-validation/receipt.json','held-render/receipt.json')},
            'allOriginalNativeWorldAndOrderedIndicesExact':True,'all14StockPairsRGBAWorldExact':True}


def compare_sparse(a,sources):
    from native_skin_palette import NativeGLB
    from native_sparse_morph import compact_native_sparse_morph, SparseResultReader
    s=a.sparse_study;q=a.sparse_readback;locked(s,SPARSE)
    d=a.output/'sparse';d.mkdir()
    old=read(s/'native-repack-receipt.json');raw=read(s/'exact-native-array-and-view-identity.json')
    receipts={}
    for role,p in sources.items():
        r=old[role]; data=p.read_bytes();out,receipt=compact_native_sparse_morph(data)
        target=d/f'private-{role}-B.glb'
        with target.open('xb') as handle:
            handle.write(out)
        require(receipt['sourceSHA256']==SOURCE[role]==r['source_sha256'] and
                receipt['candidateSHA256']==sha(target)==r['B_sha256']==sha(s/target.name)==sha(q/target.name),
                'Original sparse native B identity mismatch')
        require(len(receipt['convertedTargets'])==r['eligible_source_target_attrs'] and
                receipt['implicitZeroTargets']==r['eligible_implicit_zero_accessors'] and
                receipt['selectedDenseBytes']==r['actual_selected_dense_bytes'] and
                receipt['selectedSparseBytesWithIndexAlignment']==r['actual_selected_sparse_payload_plus_index_align'],
                'Original sparse target census/payload mismatch')
        A=NativeGLB(data);B=SparseResultReader(out);expect=raw[role]
        access=expect['all_raw_accessor_sha256']
        require(len(access)==len(A.doc['accessors'])==len(B.doc['accessors']),
                'Actual original typed accessor roster mismatch')
        for i,v in access.items():
            i=int(i)
            require(rawsha(A.array(i).tobytes())==v==rawsha(B.array(i).tobytes()),
                    'Historical raw typed bit hash mismatch')
        for i,v in expect['preserved_view_raw_sha_and_index_map'].items():
            require(rawsha(A.view(int(i)))==v['sha256']==rawsha(B.view(v['new_view'])),
                    'Original preserved raw view mismatch')
        for row in expect['actual_unchanged_image_raw_sha256']:
            require(rawsha(A.view(row['source_view']))==row['sha256']==rawsha(B.view(row['new_view'])),
                    'Original image bytes changed')
        receipts[role]={**receipt,'allHistoricalRawAccessorHashesExact':len(access),
                        'allHistoricalUnselectedViewHashesExact':len(expect['preserved_view_raw_sha_and_index_map']),
                        'allHistoricalImageViewHashesExact':len(expect['actual_unchanged_image_raw_sha256'])}
    oc=read(s/'actual-cpu-pose-normal-receipt.json');nc=read(q/'actual-cpu-pose-normal-receipt.json')
    for role in sources:
        require(excluded(oc[role],('elapsed_s',))==excluded(nc[role],('elapsed_s',)),
                'Independent actual CPU posed P/I/N readback mismatch')
        require(nc[role]['all_pose_P_I_exact'] and nc[role]['all_independent_pose_N_exact'] and
                nc[role]['max_actual_pose_P_mm']==nc[role]['max_pose_N_error']==0,
                'Actual native P/I/N parity failed')
    require(sum(r['held_native_state_count'] for r in nc.values())==23,'Unexpected CPU pose roster')
    oo=read(s/'stock-native-receipt.json');nn=read(q/'stock-native-receipt.json')
    require(excluded(oo,('roles',))==excluded(nn,('roles',)),'Stock renderer/board hash roster mismatch')
    stock={}
    for role in sources:
        x=nn['roles'][role];y=oo['roles'][role]
        require(x['paired']==y['paired'],'Actual ordinary/normal pixel comparison mismatch')
        for arm in ('A','B'):
            z=x['arms'][arm]
            require(excluded(z,('parseMs','actualTotalStageMs'))==excluded(y['arms'][arm],('parseMs','actualTotalStageMs')),
                    'Native decoded actual morph/world readback mismatch')
            require(z['allMorphRawHashesMatch'] and all(r['matches'] for r in z['allMorphHashRows']),
                    'Original morph raw typed rows differ')
        for z in x['paired']:
            require(z['A_sha']==z['B_sha'] and z['differentPixels']==z['differentChannels']==z['maxChannelDifference']==0,
                    'Actual same-pose rendered pixel mismatch')
        stock[role]={'allPairedActualOrdinaryAndNormal':len(x['paired']),
                     'allRawNativeMorphRows':len(x['arms']['B']['allMorphHashRows']),
                     'decodedTypedMorphBytes':{arm:v['decodedTypedMorphBytes'] for arm,v in x['arms'].items()},
                     'allNativeLoadedMorphHashesAndWorldReadsMatchHistorical':True,'allPairedActualPixelsExact':True}
    for row in nn['boards']:
        for base in (s,q):
            require(sha(base/'private-stock-panels'/row['file'])==row['raw_sha256'],'Original actual rendered panel bytes mismatch')
    require(sum(v['allPairedActualOrdinaryAndNormal'] for v in stock.values())==92,'Unexpected rendered-pair roster')
    return {'scope':'Exact standard implicit-zero Float32 sparse storage only, no runtime memory reduction, geometry change or full generic sparse input parser.',
            'historicalLocks':SPARSE,'freshCandidateReceipts':receipts,
            'actualCPUPoseReceipts':{r:excluded(v,('elapsed_s',)) for r,v in nc.items()},
            'stock':stock,'allActualPairedOrdinaryNormalFramesExact':True,'exactOriginalStockPanelCount':len(nn['boards']),
            'suppliedReadbackReceiptSHA256':{p:sha(q/p) for p in ('actual-cpu-pose-normal-receipt.json','stock-native-receipt.json')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','pilot','willow','index-study','index-readback','sparse-study','sparse-readback','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--module-root',type=Path,help='Optional isolated candidate tree; default repository')
    a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):
            setattr(a,k,v.resolve())
    a.output.mkdir(exist_ok=False)
    root=a.module_root or a.repo
    sys.path[:0]=[str(root/'base/qa'),str(a.repo/'base/qa')]
    source={'Pilot':a.pilot,'Willow':a.willow}
    require({k:sha(v) for k,v in source.items()}==SOURCE,'Exact original inputs required')
    result={'scope':'Actual fresh candidate bytes regenerated; supplied readbacks checked against locked historical evidence. This invocation does not recapture images.',
            'moduleSHA256':{n:sha(root/'base/qa'/n) for n in ('native_index_width.py','native_sparse_morph.py')},'sourceSHA256':SOURCE,
            'index':compare_index(a,source),'sparse':compare_sparse(a,source)}
    require({k:sha(v) for k,v in source.items()}==SOURCE,'Original source changed during replay')
    result['sourceUnchanged']=True
    (a.output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: 4 exact candidates, 14 index native poses, 28 index frames, 23 sparse native poses, 92 sparse paired frames, unchanged strict index validator and source')

if __name__=='__main__':
    main()
