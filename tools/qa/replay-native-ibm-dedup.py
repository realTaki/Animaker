"""Reproduce Q9/e68 optional native inverse-bind-storage implementation output.

Supply exact original source models, the historical authorized private study
directory, and separately executed actual native readback directory. A new
private output is always created and exact B bytes regenerated; this command
verifies supplied actual native outputs against locked history, not itself a
browser capture. Only its aggregate receipt is shareable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rawsha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def require(ok,message):
    if not ok:
        raise ValueError(message)


def skip(x,names):
    return {k:v for k,v in x.items() if k not in names}


LOCK = {
    'candidate-freeze.sha256':'8d9c93d4e69f83a708df9e06a7ba7875113f373d9a66a759effc38f051d1a1ab',
    'candidate-receipt.json':'53e876a726f358aa5e51054f87712022a6d7a02e92034a8b3ad303031559705b',
    'qualification.json':'dfa69e38795e15ebebebed5b4ccd5ece5402f86cafa02716de0f22952c9fbca0',
    'qualification-lock.sha256':'0a26adaf34803f09f29965624a0eae6b0bee29edd66cfef191343744337c10ec',
    'prereg.sha256':'74a7dee584b1d0a40a7a9917cdc367743ac17e8524ad88b007386a82d0daf59f',
    'source.py':'c2092a86e3ad509edf6e2b1ae17f80205ef863153fbedf4938fea2cf76020915',
    'compact.py':'326fe4f07301f8be8c38621977fbfa9185d2c7c7ef4a91d7cae125a4533cfada',
    'independent.py':'6f73e6edf8d7ba65fd877aaed25dabd586a6e08d15a533bed441b195cb8bb47b',
    'validate.py':'82aed1328a31e1ff837c82fcb054e4606306c88303c09450059e841d79393104',
    'capture.py':'a24f75cdd6ddd7333c74436d706ac4d1acc519fa6367902674241ce6706d301a',
    'viewer.bundle.js':'a1329fa0d276c71e4b1b85b3839007251f309e591567735529a5465f4deb6f6d',
    'config.json':'b94fdf4e56a0ee5b1fcd9929ee65247b49a18520345ae9a630013d421453bf7a',
    'render-config.json':'90a8658418a08e981e9cfbcf4e5d6209896cc4a26e712aed771a213ed3751eb9',
    'independent-native.json':'ad14c5ec5c6beb16125863479d94b9cab8c8844b4be1e64866be67d8bdaa0782',
    'official-validation/receipt.json':'7f0276678fe94b4b75220de9a3cafb66041e8bea2c267634d5e70466961b51fc',
    'held-render/receipt.json':'1a3517023395a008f55a76d31c696008d6463ed0a0f8e3e77d44ebb4a6a1af71',
    'handoff/SHA256SUMS':'fde79f38509a46e9cfd95c9bef352dacb5d9dfe319a3a530aec7a0a0d3ccfbbc',
}
SOURCE = {
    'Pilot':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede',
    'Willow':'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751',
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','study','readback','pilot','willow','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--module-root',type=Path,help='Optional isolated candidate tree')
    a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):
            setattr(a,k,v.resolve())
    a.output.mkdir(exist_ok=False)
    root=a.module_root or a.repo
    sys.path[:0]=[str(root/'base/qa'),str(a.repo/'base/qa')]
    from native_ibm_dedup import compact_native_ibm_dedup,write_native_ibm_dedup
    from native_skin_palette import NativeGLB
    s=a.study;q=a.readback
    for f,h in LOCK.items():
        require(sha(s/f)==h,'Exact historical study identity mismatch: '+f)
    source={'Pilot':a.pilot,'Willow':a.willow}
    require({k:sha(v) for k,v in source.items()}==SOURCE,'Exact original role input required')
    for f in ('candidate-freeze.sha256','candidate-receipt.json','source.py','independent.py',
              'validate.py','capture.py','viewer.bundle.js','config.json'):
        require(sha(q/f)==LOCK[f],'Original readback tool/lock identity mismatch: '+f)
    # Only local A/B path references may differ in the capture configuration.
    c=read(q/'render-config.json');o=read(s/'render-config.json')
    require(skip(c,('assets',))==skip(o,('assets',)),'Actual render roster changed')
    require({k:sha(v) for k,v in c['assets'].items()}=={k:sha(v) for k,v in o['assets'].items()},
            'Exact actual render input bytes mismatch')
    d=a.output/'candidates';d.mkdir()
    old=read(s/'candidate-receipt.json')['roles'];receipts={}
    for role,path in source.items():
        data=path.read_bytes();out,r=compact_native_ibm_dedup(data)
        target=d/(role+'.glb')
        wr=write_native_ibm_dedup(path,target)
        require(wr==r and target.read_bytes()==out,'Fresh pure/exclusive native writer mismatch')
        expected=old[role];digest=r['actualCandidateSHA256']
        require(digest==expected['actualCandidateSHA256']==sha(s/'candidates'/target.name)==sha(q/'candidates'/target.name),
                'Fresh actual B bytes mismatch')
        require(all(r[k]==v for k,v in expected.items() if k not in ('actualExclusiveStreamingWrite','actualWritingWallSeconds')),
                'Actual original alias/retained view/accessor receipt mismatch')
        receipts[role]=r
    op=read(s/'independent-native.json');np0=read(q/'independent-native.json')
    require(skip(op,('roles',))==skip(np0,('roles',)),'Independent pose source freeze mismatch')
    rows=[];rawproof={}
    for role in source:
        x=np0['roles'][role];y=op['roles'][role]
        require(skip(x,('actualWallSeconds',))==skip(y,('actualWallSeconds',)),
                'Actual original independent raw accessor/pose readback mismatch')
        rawproof[role]=skip(x,('actualPoses','actualWallSeconds'))
        for pose in x['actualPoses']:
            ident=pose['actualCase']['id']
            name=f'private-direct/{role}-{ident}.npy'
            require(pose['actualAllNativeOriginalWorldAndTrianglesNumericExact'] and
                    pose['actualStrictGeometryPredicateInputIdentical'],'Actual source physical-input mismatch')
            require(sha(q/name)==sha(s/name)==pose['actualDirectNativeWorldPrivateSHA256'],
                    'Actual direct private pose hash changed')
            require(np.array_equal(np.load(s/name,allow_pickle=False),np.load(q/name,allow_pickle=False)),
                    'Actual direct world array mismatch')
            rows.append({'role':role,'state':ident,'sourceRawV':pose['actualRawNativeVertices'],
                         'sourceTriangles':pose['actualNativeTriangles'],
                         'worldSHA256':pose['actualFullDirectNativeWorldFloat64SHA256BothExact'],
                         'triangleSHA256':pose['actualFullDirectNativeTriangleIndexSHA256BothExact'],
                         'actualWorldArraysAndPhysicalPredicateInputExact':True})
    require(len(rows)==14,'Actual direct pose roster mismatch')
    ov=read(s/'official-validation/receipt.json');nv=read(q/'official-validation/receipt.json')
    require(skip(ov,('roles',))==skip(nv,('roles',)) and
            nv['actualOfficialBinarySHA256']=='776889c27ea298201d4336179a9a66ac2ebb4cedee2e311b1b142858ee0823ed',
            'Original exact official strict binary/profile mismatch')
    official=[]
    for role in source:
        norms=[]
        for arm in ('A','B'):
            z=nv['roles'][role][arm];o=ov['roles'][role][arm]
            require(skip(z,('actualReport','actualWallSeconds','actualOriginalReportSHA256'))==
                    skip(o,('actualReport','actualWallSeconds','actualOriginalReportSHA256')),
                    'Actual validator source/exit identity mismatch')
            for base,report in ((s,o),(q,z)):
                f=base/'official-validation'/f'{role}-{arm}.json'
                require(sha(f)==report['actualOriginalReportSHA256'] and read(f)==report['actualReport'],
                        'Actual official individual report mismatch')
            r=skip(z['actualReport'],('input','executionTimeMs'))
            require(r==skip(o['actualReport'],('input','executionTimeMs')),'Exact official diagnostics/nodes summary changed')
            errors=[v['code'] for v in r['diagnostics'] if v['severity']=='error']
            warnings=[v['code'] for v in r['diagnostics'] if v['severity']=='warning']
            require(not r['valid'] and (len(errors),len(warnings))=={'Pilot':(9,25),'Willow':(35,73)}[role],
                    'Original strict error or warning count changed')
            official.append({'role':role,'arm':arm,'valid':r['valid'],'returnCode':z['actualReturncode'],
                             'errors':len(errors),'warnings':len(warnings),'allDiagnosticsExceptPathTimeExact':True})
            norms.append(r)
        require(norms[0]==norms[1],'Original and candidate official strict reports differ')
    oldrender=read(s/'held-render/receipt.json');newrender=read(q/'held-render/receipt.json')
    keys=('roles','records','parseTimings','wallSeconds')
    require(skip(oldrender,keys)==skip(newrender,keys),'Native consumer capture input/hash roster mismatch')
    runtime={}
    for role,path in source.items():
        o=NativeGLB(path.read_bytes());g=o.doc
        nor=[newrender['roles'][role+'-'+arm] for arm in ('A','B')]
        for arm,m in zip(('A','B'),nor):
            h=oldrender['roles'][role+'-'+arm]
            require(skip(m,('actualQualityParseMilliseconds',))==skip(h,('actualQualityParseMilliseconds',)),
                    'Actual native loaded owner/joint/runtime metadata mismatch')
            seen=set()
            for x in m['actualLoadedPerOwnerInverseBindRows']:
                nid=x['node'];require(nid not in seen,'Unexpected original actual loaded owner duplicate');seen.add(nid)
                sk=g['skins'][g['nodes'][nid]['skin']];joints=sk['joints'];ib=sk['inverseBindMatrices']
                require(x['jointCount']==len(joints) and x['orderedNativeBoneNodeIDs']==joints and
                        x['actualLoadedRawFloat32InverseBindSHA256']==rawsha(o.array(ib).tobytes()),
                        'Actual loaded original native joint association or IBM payload differs')
            require(len(seen)==len(g['skins']),'Original native owner roster size mismatch')
        oldrows=nor[0]['actualLoadedPerOwnerInverseBindRows'];newrows=nor[1]['actualLoadedPerOwnerInverseBindRows']
        require(oldrows==newrows,'Actual loaded original per-owner bind rows differ')
        count=sum(r['jointCount'] for r in oldrows)
        require(count=={'Pilot':1106,'Willow':42570}[role],'Actual original loaded joint count mismatch')
        cap=[r['actualUniqueSkeletonBoneMatrixBytes'] for r in nor]
        sk=[r['actualUniqueLoadedSkeletons'] for r in nor]
        require(cap[0]==cap[1] and sk[0]==sk[1]==len(g['skins']),
                'Original native runtime skeleton capacity changed')
        runtime[role]={'actualOriginalOwnerCount':len(oldrows),'actualOriginalBoneAssociationsExact':count,
                       'originalAndCandidateUniqueLoadedSkeletons':sk,'originalAndCandidateMatrixCapacityBytes':cap,
                       'allOriginalOrderedNodeIDAndRawIBMHashesExact':True}
    renders=[]
    require(len(oldrender['records'])==len(newrender['records'])==28,'Actual ordinary camera/pose roster mismatch')
    for x,y in zip(newrender['records'],oldrender['records']):
        require(skip(x,('actualRenderMilliseconds',))==skip(y,('actualRenderMilliseconds',)),
                'Historical actual native stock frame receipt mismatch')
        ident=x['id'];name=f'held-render/{ident}.npz'
        for base,rec in ((s,oldrender),(q,newrender)):
            require(sha(base/name)==rec['actualFrameNPZSHA256'][ident],'Actual stock private frame hash mismatch')
        with np.load(s/name,allow_pickle=False) as f,np.load(q/name,allow_pickle=False) as g:
            require(f.files==g.files and all(np.array_equal(f[k],g[k]) for k in f.files),
                    'Actual stock raw frame arrays differ')
        renders.append({'id':ident,'worldSHA256':x['actualPoseWorldFloat32SHA256'],
                        'colorSHA256':x['actualGBufferHashes']['color'],'actualAllSavedNativeFrameArraysExact':True})
    rm={x['id']:x for x in renders}
    for key,x in rm.items():
        if '-A-' in key:
            z=rm[key.replace('-A-','-B-',1)]
            require((x['worldSHA256'],x['colorSHA256'])==(z['worldSHA256'],z['colorSHA256']),
                    'Actual source/B stock native world or RGBA differs')
    require({k:sha(v) for k,v in source.items()}==SOURCE,'Original source changed')
    result={'scope':'Fresh final API candidate generation; supplied independent native pose/strict validator/stock captures verified against immutable historical actual evidence. No new recapture in this invocation, no source or default mutation. Storage-only alias and copy-on-write editing caution.',
            'historicalLocks':LOCK,'sourceSHA256':SOURCE,'sourceUnchanged':True,
            'moduleSHA256':sha(root/'base/qa/native_ibm_dedup.py'),'freshCandidateReceipts':receipts,
            'actualIndependentOriginalRawProof':rawproof,'actualDirectPoseRows':rows,
            'actualOfficialStrictReports':official,'actualNativeRuntimeBindData':runtime,'actualStockFrameRows':renders,
            'suppliedReadbackReceiptSHA256':{p:sha(q/p) for p in ('independent-native.json','official-validation/receipt.json','held-render/receipt.json')},
            'all14NativeDirectSourceAndCandidatePosesExact':True,'all14StockPairsWorldAndRGBAExact':True}
    (a.output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: 2 exact native B outputs, 14 direct poses and 28 actual stock frames; 1106/42570 original ordered native bone/IBM associations exact, official strict diagnostics unchanged')

if __name__=='__main__':
    main()
