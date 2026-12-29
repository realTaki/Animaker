"""Acquire ordinary original actual author endpoint observations, only front/profile before freeze."""
from body_model import *
from section_measurements import *
from PIL import Image
S=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}/PC-source-private.npz')
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
a=np.load(S);P=a['P'];F=a['F'];M=a['morphP'];names=list(a['morph_names'])
source={};truth={}
neutral=json.loads((D/'results/neutral-section-roster.json').read_text())['actualNeutralMeasurementsPx']
for case,k in [('case01','All_Slim'),('case02','All_M'),('case03','All_L')]:
    p=P+M[names.index(k)]
    q=D/f'truth-private/{case}-P.npy';np.save(q,p)
    truth[case]={'actualAuthorGlobalKey':k,'actualStoredStrength':1.0,'targetPSHA':sha(q),'sourceDeltaSHA':hashlib.sha256(M[names.index(k)].tobytes()).hexdigest(),'actualTargetMovedV':int((np.linalg.norm(M[names.index(k)],axis=1)>1e-7).sum())}
    views={};masks=[]
    for y in TRAIN:
        rgb=render(p,F,y);f=D/f'observations/{case}-{y}.png';Image.fromarray(rgb).save(f)
        m=rgb_mask(np.asarray(Image.open(f)));clip=bool(m[0].any()or m[-1].any()or m[:,0].any()or m[:,-1].any())
        views[str(y)]={'rgbSHA':sha(f),'camera':camera(y).describe(),'visiblePixels':int(m.sum()),'clipped':clip};masks.append(m)
    v=measured(*masks,'A');sa=fixed_keys(v,neutral,'A');sb=fixed_keys(v,neutral,'B')
    source[case]={'views':views,'actualMeasuredEndpointsPx':v,'qualifiedDenseKeys':sa,'qualifiedSparseKeys':sb,'allQualified':sa is not None and sb is not None and not any(x['clipped']for x in views.values())}
    print(case,'qualified',source[case]['allQualified'],'dense/sparse rows',sum(map(len,sa.values())),sum(map(len,sb.values())),flush=True)
(D/'truth-private/author-targets.json').write_text(json.dumps(truth,indent=2))
out={'protocolSHA':sha(D/'protocol.md'),'priorOnlySHA':sha(D/'prior-private/local-only.npz'),'actualNeutralRosterSHA':sha(D/'results/neutral-section-roster.json'),'actualSourceCases':source,'heldRoster':HELD,'evaluatorPrivateAuthorLockSHA':sha(D/'truth-private/author-targets.json'),'sourceScope':'Actual original native global authored endpoints; exact visible ordinary clay RGB training only. No native target coordinates to fit; no target held rendered.'}
(D/'observations/observation-lock.json').write_text(json.dumps(out,indent=2));print('observation lock',sha(D/'observations/observation-lock.json'))
