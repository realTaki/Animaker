"""Fresh optional known-C matching replay of original four actual Q3/e45 charts.

Requires exact original authorized private source-study directory. Read
source common observations and frozen predictions first, then private
evaluator-only native labels for independent scalar parity. Writes only
aggregate counts and hashes; no native shape or rail coordinates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(ok,msg):
    if not ok:raise ValueError(msg)

LOCK={'handoff-rail-correspondence/author-manifest.sha256':'7777add4628cf78f9b7c11ec5b06fad76fac9647bd2e9a583be07d1c8b82ba25',
      'private-final.sha256':'c92131761c05375b15f99b496a0313280c0c7a6db58af6083cced031ecd2fdf8',
      'qualification-prelock.sha256':'6739d35329e7f2870b8f1185c80baf8864fb1cb984ccbf6dc2a9d36fc8651078',
      'prospective-lock.sha256':'567ad595e9b01387df345c1c274f8968ef0888f0bfdc87ac00133a36e7e8823c',
      'prediction-freeze.sha256':'7f844a07acea02660b2b8d5dc50b8045db451ca0012061acb19321e9d059a956',
      'measure.py':'a11313d0cdcee45db4d2d1eab0bf9b7cacde14203b02e8256f7c5e6eefef47f4',
      'predict.py':'1aac3bfdb5f8d196728b83b2bfdaecdec138cdd55a7f0092f3c3f7795b0a6620',
      'evaluate.py':'8233c4c9c1aaf8e7de01c8d79341b28a5c0e4b2fe77cb632d3c2845ad2540ee1',
      'verify_aggregate.py':'5de3c4e611d5dad32b47c7b6b7beada9394bd5ca6e27d79815db3ea6c09ee93d',
      'qualification.json':'f442468e53a4d591dfb39fab9ece1a932919c3ce4d7b61d8e392a6266672ffc1',
      'result-private.json':'0af6c0c125cf59690b8d3020c5aaf30e2e41244cd177ec5e86499fe575e7264f',
      'independent-aggregate.json':'c7f859e3ccd0976dacadcfde4cf731b6e245ed46768f49bf4615a9ec135d4ddf'}

def verify_manifest(root,manifest):
    for line in manifest.read_text().splitlines():
        h,f=line.split('  ',1);require(sha(root/f)==h,'Original locked manifest entry mismatch '+f)

def rms(x):return float(np.sqrt(np.sum(x*x)/np.size(x)))

def metrics(x,truth,s,L,v):
    P=x['xyz'][v];truth=truth[v];s=s[v]
    ch=P[:,1]-P[:,0];real=truth[:,1]-truth[:,0]
    d=np.sqrt(np.sum((P-truth)**2,axis=-1))*1000
    values={'native_endpoint_distance_mm':d,
            'native_arc_position_error_mm':abs(x['s'][v]-s)*L*1000,
            'native_chord_width_absolute_error_mm':abs(np.sqrt(np.sum(ch**2,axis=1))-np.sqrt(np.sum(real**2,axis=1)))*1000,
            'native_signed_chord_angle_error_deg':np.array([np.degrees(np.arctan2(np.linalg.norm(np.cross(b,a)),b@a))for b,a in zip(ch,real)]),
            'native_midpoint_error_mm':np.sqrt(np.sum(((P-truth).sum(1)*500)**2,axis=1))}
    out={k:dict(mean=float(np.mean(y)),RMS=rms(y),p95=float(np.percentile(y,95)),max=float(np.max(y)))for k,y in values.items()}
    out['native_per_rail_RMS_mm']=[rms(d[:,k])for k in range(2)]
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','study','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--module-root',type=Path);a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,v.resolve())
    e=a.study;root=a.module_root or a.repo;a.output.mkdir(exist_ok=False)
    for f,h in LOCK.items():require(sha(e/f)==h,'Original e45 locked evidence mismatch '+f)
    author=e/'handoff-rail-correspondence';verify_manifest(author,author/'author-manifest.sha256')
    for mf in ('private-final.sha256','qualification-prelock.sha256','prospective-lock.sha256','prediction-freeze.sha256'):
        verify_manifest(e,e/mf)
    canon=a.repo/'researches/Q3/e45'
    require(sha(canon/'author-manifest.sha256')==LOCK['handoff-rail-correspondence/author-manifest.sha256'],'Canonical archived actual author evidence changed')
    require(sha(canon/'measure.py')==LOCK['measure.py'] and sha(canon/'predict.py')==LOCK['predict.py'],'Canonical original source algorithm changed')
    sys.path.insert(0,str(root/'base/fit'))
    from known_centerline_rail_match import match_known_centerline_rails
    q=read(e/'qualification.json');history=read(e/'result-private.json');independent=read(e/'independent-aggregate.json')
    require(q['qualified'] and not q['native_true_pair_errors_read'] and not q['arm_predictions_written'],'Original source qualification scope mismatch')
    require(history['qualification_sha256']==LOCK['qualification.json'] and history['prediction_freeze_sha256']==LOCK['prediction-freeze.sha256'] and history['passed'],'Historical original actual source verdict mismatch')
    require(independent['all_pass'] and independent['checks']==116 and independent['result_sha256']==LOCK['result-private.json'],'Original independent static arithmetic audit mismatch')
    rows=[];computed=[]
    require(len(q['selected'])==len(history['targets'])==4,'Historical four exact actual charts expected')
    # Fresh match using only original common observations. All 8 A/B arrays
    # must be identical to frozen predictions before reading actual paired labels.
    for spec,h in zip(q['selected'],history['targets']):
        code=spec['code'];require(code==h['code'],'Original chart roster mismatch')
        common=e/'private/common'/f'{code}.npz'
        require(sha(common)==spec['common_input_sha256'],'Original source common input changed')
        with np.load(common,allow_pickle=False)as z:
            require(set(z.files)=={'C','t','rails','rail_length_m'},'Original common source schema mismatch')
            C,t,rails,L=[z[k]for k in ('C','t','rails','rail_length_m')]
        r=match_known_centerline_rails(C,t,rails)
        require(all(spec[k]==v for k,v in r['original_observation_qualification'].items()),'Actual original observable qualification/support mismatch')
        require(r['post_order_guard_valid_count']==h['B_covered']==len(r['B']['rows'])
                and r['support']['individual_global_multiple_roots']==0,'Original fully qualified actual correspondence/order scope mismatch')
        out={'chart':code,'commonInputSHA256':sha(common),'originalObservedQualification':r['original_observation_qualification'],
             'actualInputCAndMeasuredRailsHashes':{'C':digest(C),'t':digest(t),'rails':digest(rails)},
             'actualOriginalPairedQueryCount':len(r['B']['rows']),'arms':{}}
        for arm in ('A','B'):
            old=e/'private/predictions'/f'{code}-{arm}.npz';receipt=read(old.with_suffix('.json'))
            require(sha(old)==receipt['output_sha256'] and receipt['common_sha256']==sha(common)and not receipt['native_evaluator_rows_read'],'Original frozen common-only output receipt mismatch')
            v=r[arm]
            with np.load(old,allow_pickle=False)as z:
                require(set(z.files)==set(v),'Original candidate output roster changed')
                for k in z.files:
                    require(z[k].shape==v[k].shape and z[k].dtype==v[k].dtype and z[k].tobytes()==v[k].tobytes(),
                            'Actual original B/A complete array byte mismatch '+k)
            out['arms'][arm]={'originalFrozenPredictionSHA256':sha(old),'allFiveOriginalTypedArraysByteExact':True,
                              'actualArraySHA256':{k:digest(x)for k,x in v.items()},'matchedQueries':int(v['valid'].sum())}
        computed.append((spec,h,r,L));rows.append(out)
        print(code,out['actualOriginalPairedQueryCount'],'actual A/B exact typed arrays',flush=True)
    # Original evaluator-only author correspondence opened only after complete
    # actual new output parity. Independent numeric scalar check, no retiming.
    names=['native_endpoint_distance_mm','native_arc_position_error_mm','native_chord_width_absolute_error_mm','native_signed_chord_angle_error_deg','native_midpoint_error_mm']
    agg={};checks=0
    def check(x,y):
        nonlocal checks
        require(np.allclose(x,y,rtol=0,atol=1e-10),'Original actual independent numeric metric mismatch');checks+=1
    for out,(spec,h,r,L)in zip(rows,computed):
        native=e/'private/evaluator-only'/f"{spec['code']}.npz"
        require(sha(native)==spec['evaluator_only_native_pair_sha256'],'Original actual evaluator-only native label packet mismatch')
        with np.load(native,allow_pickle=False)as z:
            # Original actual endpoint anchors exact, then only original
            # labelled row indices; no new source interpretation.
            require(np.array_equal(z['native_pair_xyz'][[0,-1]],r['B']['endpoints']),'Original native endpoint anchors changed')
            truth=z['native_pair_xyz'][r['B']['rows']];t=z['native_pair_s'][r['B']['rows']]
        v=r['B']['valid'];require(v.all(),'Original full actual support missing')
        out['originalNativeEvaluatorOnlySHA256']=sha(native);out['originalEndpointAnchorsExact']=True;out['nativeMetrics']={}
        for arm in ('A','B'):
            m=metrics(r[arm],truth,t,L,v);old=h['matched'][arm]
            for k in names:
                check([m[k][h]for h in ('mean','RMS','p95','max')],[old[k][h]for h in ('mean','RMS','p95','max')])
                agg.setdefault((k,arm),[]).append(m[k]['RMS'])
            check(m['native_per_rail_RMS_mm'],old['native_per_rail_RMS_mm'])
            out['nativeMetrics'][arm]={k:m[k]['RMS']for k in names}
    aggregate={k:{arm:float(np.mean(agg[k,arm]))for arm in ('A','B')}for k in names}
    for k,m in aggregate.items():
        for arm,v in m.items():
            check(v,history['equal_owner_matched_RMS'][k][arm]);check(v,independent['equal_owner_matched_RMS'][k][arm])
    total=sum(r['actualOriginalPairedQueryCount']for r in rows)
    require(total==history['B_matched_native_paired_rows']==history['total_interior_native_paired_rows']==157 and all(history['gates'].values()),
            'Original genuine positive scoped matched observation or historical gate mismatch')
    result={'scope':'Fresh untimed implementation parity for the original four actual known measured 3D guide/independent rail charts. Original paired label evaluator remains independent; no source model, new fitting, source/derived raw coordinates, image/surface/physical result, default change or retiming.',
            'historicalLocks':LOCK,'optionalModuleSHA256':sha(root/'base/fit/known_centerline_rail_match.py'),
            'actualOriginalChartRows':rows,'actualOriginalAAndBTypedPredictionArraysByteExact':8,
            'actualPairedInteriorRowsExact':157,'actualNativeLabelIndependentScalarChecks':checks,
            'actualEqualOwnerMatchedRMS':aggregate,'originalScientificGateMap':history['gates'],'originalScopedGateCount':'5/5',
            'originalIndependentStaticAuditChecks':116,'noNewTimingComparison':True}
    (a.output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: four actual original charts, all eight complete A/B typed prediction arrays exact; all157 actual paired rows and original native labelled scalar evidence, original5/5 unchanged; no retiming.',flush=True)

if __name__=='__main__':main()
