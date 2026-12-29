"""Postfreeze native source-relative crossing identity regions, no additional fit or render.
Actual source native dominant skin joints classify faces, not source truth passed into fit.
"""
import numpy as np,json,collections,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
S=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}/PC-source-private.npz')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
a=np.load(S);P,F,W,N=a['P'],a['F'],a['W'].copy(),a['joints'];valid=np.isfinite(W).all(1)
for v in np.where(~valid)[0]:
    u=np.unique(F[(F==v).any(1)]);j=u[valid[u]];k=int(j[np.argmin(np.linalg.norm(P[j]-P[v],axis=1))]);W[v]=W[k]
def region(n):
    if any(k in n for k in ['Index','Middle','Ring','Little','Thumb','Hand']):return 'hand/digits'
    if 'Toe'in n or 'Foot'in n:return 'foot/toes'
    if 'LowerLeg'in n:return 'lowerleg'
    if 'UpperLeg'in n:return 'upperleg'
    if 'LowerArm'in n:return 'forearm'
    if 'UpperArm'in n or 'Shoulder'in n:return 'upperarm/shoulder'
    if 'Neck'in n or 'Head'in n:return 'neck'
    return 'torso/hips'
joint=N[W[F].mean(1).argmax(1)];reg=np.array([region(x)for x in joint])
ev=json.loads((D/'results/evaluation.json').read_text());fit=json.loads((D/'results/candidate-freeze.json').read_text())
out={'evaluationSHA':sha(D/'results/evaluation.json'),'actualSourceRegionScope':'Original face mean native weights dominant joint group, not a visible anatomy segmentation. Contact ID membership from actual standard native posed evaluator only; no rerender/refit.','cases':[]}
for c,f in zip(ev['actualCases'],fit['actualCases']):
    case=c['case'];T=np.load(D/f'truth-private/{case}-P.npy');row={'case':case,'actualAuthorKey':c['actualAuthorTarget']['actualAuthorGlobalKey'],'regions':{}}
    for arm,v in zip('AB',f['arms']):
        Q=np.load(D/f'results/candidates-private/{case}-{arm}-P.npy');e=np.linalg.norm(T-Q,axis=1)*1000
        vr=np.array([region(x) for x in N[W.argmax(1)]]);per={}
        for k in sorted(set(vr)):
            z=e[vr==k];per[k]={'V':len(z),'RMSMM':float(np.sqrt(np.mean(z*z))),'p95MM':float(np.percentile(z,95)),'maxMM':float(z.max())}
        states={}
        for s,x in c['actualNativeStates'].items():
            ids=x['arms'][arm]['newStrictPairIDs'];count=collections.Counter('|'.join(sorted((reg[a],reg[b])))for a,b in ids)
            states[s]={'actualNewPairs':len(ids),'dominantNativeJointRegions':dict(count)}
        row['regions'][arm]={'trueRestRegionError':per,'actualNewPairRegionCounts':states}
    out['cases'].append(row)
(D/'results/actual-native-contact-regions.json').write_text(json.dumps(out,indent=2))
for c in out['cases']:
    for arm,x in c['regions'].items():
        print(c['case'],arm,'region novelties', {s:y['dominantNativeJointRegions']for s,y in x['actualNewPairRegionCounts'].items()},'worst region RMS',max((z['RMSMM'],k)for k,z in x['trueRestRegionError'].items()))
