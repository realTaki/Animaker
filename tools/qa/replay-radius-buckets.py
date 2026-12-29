"""Fresh exact implementation replay on all 12 actual native Q9/e64/e67 blocks.

Provide the original authorized historical private study directories and an
exact canonical QA source checkout. This reads locked private posed native
arrays locally, performs one fresh exact canonical/optional computation per
block, checks both original frozen candidate/strict/novel identities and
source-specific novel denominators. No performance retiming or public raw data.
Only the aggregate receipt is shareable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def require(ok,message):
    if not ok:
        raise ValueError(message)


def verify_manifest(root,manifest):
    for line in manifest.read_text().splitlines():
        h,name=line.split('  ',1)
        require(sha(root/name)==h,'Original manifest entry mismatch: '+name)


def novel_pairs(current,rest):
    a=set(map(tuple,current));b=set(map(tuple,rest))
    return np.asarray(sorted(a-b),dtype=int).reshape(-1,2)


LOCK = {'e64': {'private-final.sha256': '0b3ccfe136c455d76aefaaa60067e313d1d3ae5e5b5de1570077bd824d2dbdb6',
         'prospective-lock.sha256': 'e5914be2efcb815feef88ca87c0c49acc5caae24dda0c456bea283f889d3ab22',
         'qualification.json': '225d765c238681301bd7b7777cc1b657705a29b62f93df0c8856549b68121564',
         'result-private.json': '34297f788ab6928374f21f1e65291f4d24238c794e6fbc91e7ebab10cd871d17',
         'broadphase.py': 'e1ab02dd414e7a2b6a253490a37814f26536cc0a23b0c68cc25928f6cce979e9',
         'source_observe.py': 'be2934094364e716e9ef3299950815c9ea7bfa5f85184c36b094545b85c3d2f3',
         'independent-aggregate.json': '85127882983fc0c12c36d3f0aeff44a721bb0830668f63c00846c58eaf91c336',
         'private/exact-identity-reference.npz': 'fe6817acfe8e0ee72f930fecf1810cbfb69e11a305899aa6d7a1957211ed1a8b',
         'handoff-radius-broadphase/author-manifest.sha256': '2758e4883ea15269ee9d16113477a368235fefab22e2c812361c4ec1ff4e63da'},
 'e67': {'private-final.sha256': '171b58d043fdbd7d996de3ac5d81308e3308e12e857b2dd5548d5273250bd753',
         'prospective-lock.sha256': '8fe7cfb7956e29c2759b2f263a54a3fce19ac307cdcb24634d82efb6f2f6b63d',
         'qualification.json': '813ecdf1daa28afb1f0fd3ca71e23976b81fca9c270f30090d8ca2a7356245dd',
         'result-private.json': '3f27a02c81e8255d4471381c353632a784d5da8212dac331254ab3f6f6f4f982',
         'broadphase.py': 'e1ab02dd414e7a2b6a253490a37814f26536cc0a23b0c68cc25928f6cce979e9',
         'source_qualify.py': '1c579a5a6afce1a88ebe7e9b98e9c871bc97ac6b2bbe1ab9604cf8cb5548f34b',
         'independent-aggregate.json': '3e0f65858ddb3f667cafcb17fe60ddc6739288cea1b5350b4e1ec9016f67a2fb',
         'private/reference/canonical-source-reference.npz': '5053870092040b6a401ee184f0e204382fc6198e82cd93755cb664a4c512af02',
         'private/exact-postcanonical-reference.npz': '9cea2f050bee5fb6888f9a01195fee965de90c03f071e5e2d434591d16aa4c98',
         'handoff-broadphase-native-density/author-manifest.sha256': '51bd2175d786021da107df3af4f04612debf36e191774664e042064190f951f8'}}

CANONICAL='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8'
ORIGINAL_ALGORITHM='e1ab02dd414e7a2b6a253490a37814f26536cc0a23b0c68cc25928f6cce979e9'


def audit(name,root):
    from strict_crossing_gate import candidates,penetrating
    from radius_bucket_contacts import radius_bucket_exact_with_receipt
    for p,h in LOCK[name].items():
        require(sha(root/p)==h,'Exact historical locked file mismatch: '+name+'/'+p)
    require(sha(root/'broadphase.py')==ORIGINAL_ALGORITHM,'Original same five-radius source algorithm mismatch')
    verify_manifest(root,root/'private-final.sha256')
    handoff={'e64':'handoff-radius-broadphase','e67':'handoff-broadphase-native-density'}[name]
    verify_manifest(root/handoff,root/handoff/'author-manifest.sha256')
    qualify=read(root/'qualification.json');history=read(root/'result-private.json')
    require(history['qualification_sha256']==sha(root/'qualification.json'),'Original source qualification mismatch')
    require(history['prospective_lock_sha256']==sha(root/'prospective-lock.sha256'),'Original prereg lock mismatch')
    blocks=qualify['blocks'];old={r['block']:r for r in history['blocks']}
    require(len(blocks)==len(old)=={'e64':4,'e67':8}[name],'Actual source block roster mismatch')
    finalpath=root/('private/exact-identity-reference.npz' if name=='e64' else 'private/exact-postcanonical-reference.npz')
    originalresultkey='private_exact_identity_sha256' if name=='e64' else 'private_exact_postcanonical_reference_sha256'
    require(sha(finalpath)==history[originalresultkey],'Original canonical reference array identity mismatch')
    ref=np.load(finalpath,allow_pickle=False)
    pre=None
    if name=='e67':
        prepath=root/'private/reference/canonical-source-reference.npz'
        require(sha(prepath)==qualify['canonical_reference_sha256']==history['source_qualification_known_canonical_reference_sha256'],
                'Actual historical prequalified source reference mismatch')
        pre=np.load(prepath,allow_pickle=False)
    rows=[];source_strict={}
    try:
        for block in blocks:
            key=block['block'];f=root/'private/input'/f'{key}.npz'
            require(sha(f)==block['private_input_sha256'],'Actual original native posed input payload changed')
            with np.load(f,allow_pickle=False) as z:
                require(z.files==['P','F','ch'],'Unexpected original native input schema')
                P,F,ch=z['P'],z['F'],z['ch']
            if name=='e64':
                require(digest(P)==block['actual_pose_geometry_sha256'] and digest(F)==block['source_stable_face_indices_sha256']
                        and digest(ch)==block['source_original_ROI_sha256'],'Actual original source pose/raw ID hash mismatch')
            else:
                require(digest(P)==block['actual_raw_pose_geometry_sha256'] and digest(F)==block['true_original_raw_F_sha256']
                        and ch.all(),'Actual original native raw full-domain pose hash mismatch')
            require(P.dtype==np.dtype('float64') and F.dtype.kind in 'iu' and ch.dtype.kind=='b',
                    'Actual source original native input dtype mismatch')
            # One independently called canonical computation, one optional
            # implementation computation. No comparison timing or new science.
            a=candidates(P,F,ch);T=P[F]
            labels=a[penetrating(T[a[:,0]],T[a[:,1]])|penetrating(T[a[:,1]],T[a[:,0]])]
            b,z,receipt=radius_bucket_exact_with_receipt(P,F,ch)
            ca=ref[key+'_canonical_candidates'];cs=ref[key+'_canonical_strict']
            require(a.tobytes()==b.tobytes()==ca.tobytes(),'Actual complete native conservative ID array mismatch')
            require(labels.tobytes()==z.tobytes()==cs.tobytes(),'Actual complete native strict ID array mismatch')
            if pre is not None:
                require(ca.tobytes()==pre[key+'_canonical_candidates'].tobytes() and
                        cs.tobytes()==pre[key+'_canonical_strict'].tobytes(),
                        'Actual prequalified canonical source array mismatch')
                require(digest(b)==block['canonical_known_candidate_sha256'] and digest(z)==block['canonical_known_strict_sha256'],
                        'Actual prequalified source candidate/strict hashes changed')
            h=old[key]['exact_reference'];m=old[key]['per_method_medians']['B']
            require((len(b),len(z),digest(b),digest(z))==(h['candidate_pairs'],h['strict_pairs'],h['candidate_sha256'],h['strict_sha256']),
                    'Actual original candidate/strict count or digest mismatch')
            require(receipt['rawNeighborOccurrences']==m['raw_query_neighbor_occurrences'] and
                    receipt['maxRawNeighborsSingleSelectedFace']==m['max_raw_neighbors_single_selected_face'],
                    'Original exact bucket enumeration counts changed')
            source_strict[key]=z
            rows.append({'block':key,'source':block['source'],'sourceInputSHA256':sha(f),
                         'actualSourcePoseSHA256':digest(P),'actualOriginalFaceOrderSHA256':digest(F),
                         'actualOriginalSelectedMaskSHA256':digest(ch),'actualCandidateCount':len(b),
                         'actualStrictCount':len(z),'actualCandidateSHA256':digest(b),'actualStrictSHA256':digest(z),
                         'enumeration':receipt,'allExactOriginalCandidateAndStrictIDs':True})
            print(name,key,len(b),len(z),'exact',flush=True)
        if name=='e64':
            novelty={}
            for b in ('W073','W217'):
                z=novel_pairs(source_strict[b],source_strict['W0'])
                h=history['actual_novel_source_rest_pair_counts'][b]
                require(z.tobytes()==ref[b+'_novel_source_rest_strict'].tobytes() and
                        len(z)==h['actual_novel_source_rest_strict_count']==0 and
                        digest(z)==h['novel_sorted_pair_sha256'],'Historical missing source novelty changed')
                novelty[b]={'count':len(z),'sha256':digest(z)}
            require(sum(x['actualCandidateCount'] for x in rows)==371627 and
                    sum(x['actualStrictCount'] for x in rows)==11175,'Original e64 totals mismatch')
            novel={'scope':'Original Willow sampled states lack novel original strict IDs; e64 5/6 unchanged.',
                   'sourceStates':novelty}
        else:
            novel={}
            for role,base in (('PC','P0'),('Mobile','M0')):
                members=[b for b in blocks if b['source']==role]
                union=set();count=0;individual=[]
                for b in members:
                    key=b['block'];z=novel_pairs(source_strict[key],source_strict[base]);h=old[key]['exact_reference']
                    require(z.tobytes()==ref[key+'_canonical_novel_vs_own_rest'].tobytes()==pre[key+'_canonical_novel_vs_rest'].tobytes(),
                            'Actual original novel source-relative exact pair array mismatch')
                    require(len(z)==h['novel_count']==b['canonical_known_novel_vs_own_rest_count'] and
                            digest(z)==h['novel_sha256']==b['canonical_known_novel_vs_own_rest_sha256'],
                            'Actual genuine source novelty count or hash mismatch')
                    count+=len(z);union.update(map(tuple,z));individual.append({'block':key,'count':len(z),'sha256':digest(z)})
                total=np.asarray(sorted(union),dtype=int).reshape(-1,2);h=history['actual_source_specific_novel_raw_original_IDs'][role]
                require(len(total)==h['source_specific_unique_novel_raw_original_pair_ID_count']=={'PC':20,'Mobile':17}[role] and
                        count==h['source_specific_novel_original_occurrences'] and
                        digest(total)==h['unique_novel_original_ID_sha256'],
                        'Actual native novel source ID union mismatch')
                novel[role]={'actualSourceSpecificNovelIDCount':len(total),'actualNovelOccurrenceCount':count,
                             'actualUniqueNovelSHA256':digest(total),'actualStateRows':individual}
            require(sum(x['actualCandidateCount'] for x in rows)==83384 and
                    sum(x['actualStrictCount'] for x in rows)==245,'Original e67 totals mismatch')
    finally:
        ref.close()
        if pre is not None:
            pre.close()
    return {'historicalLocks':LOCK[name],'actualBlockRows':rows,'actualNovelSourceRelativeEvidence':novel,
            'allActualConservativeAndStrictArraysByteExact':True,
            'allOriginalRawNeighborEnumerationCountsExact':True,
            'actualOriginalScientificPass':history['passed'],'actualOriginalScientificGateCount':sum(history['gates'].values()),
            'actualOriginalScientificTotalGates':len(history['gates']),'actualOriginalScientificGates':history['gates'],
            'noNewTimingComparison':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','e64','e67','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--module-root',type=Path,help='Optional isolated candidate tree')
    a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):
            setattr(a,k,v.resolve())
    a.output.mkdir(exist_ok=False)
    root=a.module_root or a.repo
    sys.path[:0]=[str(root/'base/qa'),str(a.repo/'base/qa')]
    import strict_crossing_gate as canonical
    require(sha(canonical.__file__)==CANONICAL,'Exact original raw adjacency/strict implementation changed')
    result={'scope':'Actual fresh untimed implementation parity on original locked posed native Float64/raw indexed domains. Original timing, abstention, gate counts and adjacency scope unchanged; no source geometry or defaults modified.',
            'rawCanonicalSHA256':CANONICAL,'optionalModuleSHA256':sha(root/'base/qa/radius_bucket_contacts.py'),
            'e64':audit('e64',a.e64),'e67':audit('e67',a.e67),
            'all12NativeOriginalActualSourceBlocksExact':True}
    (a.output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: all12 actual native source blocks, 455011 candidate and 11420 strict occurrences byte exact; e64 missing novelty preserved, e67 real PC20/Mobile17 exact. No timing comparison.')


if __name__=='__main__':
    main()
