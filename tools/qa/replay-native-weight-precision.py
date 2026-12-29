"""Exact source-only engineering replay of actual Q9/e61 native precision.

Requires authorized original study/source directories, pinned same renderer
and canonical QA tools. New output is private; publish aggregate receipt only.
No changed source, new fit, new thresholds or new performance claims.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(ok,msg):
    if not ok:raise ValueError(msg)

LOCK={'handoff/SHA256SUMS':'2eda8bda56b287c95310a84c1f2c013e563e9088c7cc2b7b664172fb64d3c215',
      'prereg.sha256':'b2d471b7421bf9dbf6c4d7009972d9287fafdb52658fdf4e969e80e9a3079fc4',
      'dependency-pins.sha256':'dd0a57ea3519e9ab3b5cbbee56b4468c8f2e94c36e41831ad4c095e9beb4c872',
      'candidate-freeze.sha256':'5191b82bc31fea039f64852651bee0e2488e8c934d3671583bbf5fe8a60e232e',
      'result.json':'76028d199b310b258a08f9c175bd8702ce3af81021ab49d106ade7854107aea8',
      'run-receipt.json':'a398c711995ce09470cebccdbc7c3a0345fa452d0edc4381e377d4132182cd06',
      'held-render/receipt.json':'30fc916272e59764a029f73acee1a4f2806c987402fefc0a95798edb549fae8b',
      'render-config.json':'4bab5f3488a75446fa5474ed3be53cd542bd6b57baebd3c730b81732a51975c2'}

def verify_manifest(root,manifest):
    for line in manifest.read_text().splitlines():
        h,name=line.split(maxsplit=1);require(sha(root/name)==h,'Original author manifest mismatch '+name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','study','source-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--module-root',type=Path);a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,v.resolve())
    root=a.module_root or a.repo;e=a.study;out=a.output;out.mkdir(exist_ok=False)
    for f,h in LOCK.items():require(sha(e/f)==h,'Original frozen evidence mismatch '+f)
    verify_manifest(e/'handoff',e/'handoff/SHA256SUMS')
    verify_manifest(e,e/'prereg.sha256');verify_manifest(e,e/'candidate-freeze.sha256')
    for line in (e/'dependency-pins.sha256').read_text().splitlines():
        h,name=line.split(maxsplit=1)
        markers=[s for s in ('/base/qa/','/node_modules/')if s in name]
        require(len(markers)==1,'Unexpected original dependency path layout')
        require(sha(a.repo/(markers[0][1:]+name.split(markers[0],1)[1]))==h,'Pinned native dependency changed')
    sys.path[:0]=[str(root/'base/qa'),str(a.repo/'base/qa'),str(e)]
    from native_weight_precision import write_native_weight_precision
    import source
    # Original source qualification and direct evaluator code is unchanged.
    # Explicit local custody mapping affects paths only.
    source.ROOT=a.source_root;source.R=a.repo
    import quantize
    import evaluate
    from posed_glb import PosedGLB
    hist=read(e/'result.json');author=read(e/'run-receipt.json')
    c=read(e/'config.json');cfg=read(e/'render-config.json');oldcap=read(e/'held-render/receipt.json')
    result={'scope':'Fresh exact engineering output and native context parity for the original sampled e61 study. Same original native F32 source and four existing lossy candidate byte identities; no source/default change or scientific re-scoring.',
            'originalLocks':LOCK,'moduleSHA256':sha(root/'base/qa/native_weight_precision.py'),
            'originalSourceSchemaAndAuthorCandidateReceiptsExact':True,'roles':{}}
    cand=out/'candidates';cand.mkdir();inputs={};qual={}
    for role in c['roleOrder']:
        _,z=source.source(role);qual[role]=z
        original=source.paths(role)['native'];require(sha(original)==author['actualSourceSHA256'][role],'Native F32 source mismatch')
        inputs[role+'-F32']=str(original);result['roles'][role]={'sourceSHA256':sha(original),'candidateReproduction':{}}
        for bits in (8,16):
            arm=f'U{bits}';f=cand/f'{role}-{arm}.glb'
            r=write_native_weight_precision(original,f,bits);old=e/'candidates'/f'{role}-{arm}.glb'
            require(f.read_bytes()==old.read_bytes() and sha(f)==author['actualCandidateSHA256'][role][arm],'Original native candidate bytes changed')
            # The original frozen independent source-layout decoder/readback
            # verifies unselected arrays, original physical source row groups.
            v=quantize.verify(role,original,f,5121 if bits==8 else 5123)
            h=hist['roles'][role]['actualCandidateStorage'][arm]
            require(all(v[k]==h[k]for k in v),'Original actual storage and physical duplicate-row receipts mismatch')
            result['roles'][role]['candidateReproduction'][arm]={**r,'originalCompleteCandidateBytesExact':True,
                         'originalIndependentSourceLayoutAndPhysicalDuplicateRowsExact':True}
            inputs[role+'-'+arm]=str(f)
    require(set(inputs)==set(cfg['assets']),'Original native capture asset roster changed')
    for k,v in cfg['assets'].items():require(sha(inputs[k])==oldcap['inputSHA256'][k],'Original stock source asset bytes mismatch')
    cfg['assets']=inputs
    cfgfile=out/'render-config.json';cfgfile.write_text(json.dumps(cfg,indent=2)+'\n')
    with (out/'capture.log').open('x')as log:
        subprocess.run([sys.executable,'-B',str(e/'capture.py'),str(cfgfile),str(out/'held-render')],check=True,stdout=log,stderr=subprocess.STDOUT)
    fresh=read(out/'held-render/receipt.json')
    require(fresh['inputSHA256']==oldcap['inputSHA256'] and fresh['roles']==oldcap['roles'] and
            fresh['actualLoadedWeightSHA256']==oldcap['actualLoadedWeightSHA256'],'Original stock native loader/attribute/weight receipts changed')
    oldrows={x['id']:x for x in oldcap['records']};newrows={x['id']:x for x in fresh['records']}
    require(len(oldrows)==len(newrows)==42 and set(oldrows)==set(newrows),'Exact 42 native stock recordings expected')
    total=0
    for role in c['roleOrder']:
        z=qual[role];models={arm:PosedGLB(Path(inputs[role+'-'+arm]))for arm in c['armOrder']}
        rr=result['roles'][role];rr['actualLoadedWeightBytesExact']=True;rr['actualContexts']=[]
        for arm in c['armOrder']:
            key=role+'-'+arm;old=e/'held-render'/f'{key}-loaded-W.bin';new=out/'held-render'/f'{key}-loaded-W.bin'
            require(old.read_bytes()==new.read_bytes() and sha(new)==oldcap['actualLoadedWeightSHA256'][key],'Original loaded native raw W changed')
        for case,hstate in zip(c['cases'],hist['roles'][role]['actualCaseRows']):
            require(case==hstate['case'],'Original held case roster mismatch')
            rec={'case':case['id'],'arms':{}}
            for arm in c['armOrder']:
                key=role+'-'+arm+'-'+case['id'];h=hstate['arms'][arm];oldrow=oldrows[key];newrow=newrows[key]
                require({k:v for k,v in oldrow.items()if k!='actualRenderReadMilliseconds'}==
                        {k:v for k,v in newrow.items()if k!='actualRenderReadMilliseconds'},
                        'Actual original native render camera/world/G-buffer hash mismatch')
                oldfile=e/'held-render'/f'{key}.npz';newfile=out/'held-render'/f'{key}.npz'
                require(sha(oldfile)==oldcap['actualFrameNPZSHA256'][key] and sha(newfile)==fresh['actualFrameNPZSHA256'][key],
                        'Native capture file receipt mismatch')
                with np.load(oldfile,allow_pickle=False)as x,np.load(newfile,allow_pickle=False)as y:
                    require(x.files==y.files and all(x[k].tobytes()==y[k].tobytes()for k in x.files),'Actual stock raw world/RGBA arrays differ')
                raw,P,dup=source.state(models[arm],z,case);N=source.posed_normal(models[arm],z,case)
                pairs,degens,minarea=evaluate.identities(P,z['F']);strict=evaluate.pairarray(pairs);deg=np.asarray(sorted(degens),'<i8')
                orig=e/'private-evaluation'/f'{key}.npz'
                require(sha(orig)==h['actualPrivateGeometryWitnessSHA256'],'Original direct geometry witness custody mismatch')
                with np.load(orig,allow_pickle=False)as x:
                    for k,y in [('worldPhysical',P),('worldRaw',raw),('directNormal',N),('strictPairs',strict),('degenIDs',deg)]:
                        require(x[k].dtype==y.dtype and x[k].shape==y.shape and x[k].tobytes()==y.tobytes(),
                                'Actual original full direct typed/native physical array mismatch '+k)
                require(digest(raw.astype('<f8'))==h['actualDirectWorldSHA256'] and digest(P.astype('<f8'))==h['actualPhysicalWorldSHA256']
                        and digest(N.astype('<f8'))==h['actualDirectMorphedSkinnedCornerNormalSHA256']
                        and digest(strict)==h['actualStrictPairIDsSHA256'] and digest(deg)==h['actualDegenerateIDsSHA256']
                        and minarea==h['actualMinTwiceAreaM2'] and dup==h['actualRawDuplicatePoseMaxM'],
                        'Original direct metrics/identity mismatch')
                rec['arms'][arm]={'actualDirectWorldSHA256':h['actualDirectWorldSHA256'],'actualOriginalDirectNSHA256':h['actualDirectMorphedSkinnedCornerNormalSHA256'],
                                  'actualStrictCount':len(strict),'actualStrictSHA256':digest(strict),'actualDegenerateCount':len(deg),'actualDegenerateSHA256':digest(deg),
                                  'actualOriginalSourceRelativeNewPairs':h['actualSourceRelativeNewPairCount'],
                                  'actualOriginalSourceRelativeNewDegens':h['actualSourceRelativeNewDegenerates'],
                                  'actualDirectAndPhysicalExact':True,'actualFreshNativeStockRecordAndArraysExact':True}
                total+=1
            rr['actualContexts'].append(rec);print(role,case['id'],'three native contexts exact',flush=True)
    require(total==42,'Actual native context count changed')
    result.update(actualFourCompleteCandidateBytesExact=True,actual42FreshOriginalNativeStockContextsExact=True,
                  actual42DirectNativePAndNAndStrictIdentityContextsExact=True,actualOriginalLoadedTypedWeightAndNonWeightAttributesExact=True,
                  actualCaptureConfigPathOnlySHA256=sha(cfgfile),actualFreshPrivateStockReceiptSHA256=sha(out/'held-render/receipt.json'),
                  originalScopedPerPrecisionGates={k:{'passed':v['passed'],'total':v['total'],'strictPass':v['strictPass'],'macroMaxRawWorldMm':v['macroMaxRawWorldMm'],'newStrictPairOccurrences':v['newStrictPairOccurrences'],'newDegenerateOccurrences':v['newDegenerateOccurrences']}for k,v in hist['perPrecisionGates'].items()})
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: four complete original native lossy candidate byte identities; 42 fresh stock+42 direct native P/N/strict source contexts, original loaded typed W and non-W unchanged. Original science unchanged.')

if __name__=='__main__':main()
