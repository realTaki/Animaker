"""Actual original three stored native author local source endpoints; only matched ordinary RGB input."""
from hand_model import *
S=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}/PC-source-private.npz')
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
a=np.load(S);P,F=a['P'],a['F'];names=list(a['morph_names']);M=a['morphP']
private={};actual={}
for case,k in [('case01','Hand_M'),('case02','LowerArm_M'),('case03','LowerArm_Slim')]:
    p=P+M[names.index(k)];fn=D/f'truth-private/{case}-P.npy';np.save(fn,p);private[case]={'nativeAuthorLocalKey':k,'nativeOriginalKeyWeight':1.,'actualTrueTargetSHA':sha(fn)}
    rows={}
    for arm in 'AB':
        rows[arm]={}
        for v in VIEWS:
            cam=camera(arm,v);rgb=render(p,F,cam);fn=D/f'observations/{case}-{arm}-{v}.png';Image.fromarray(rgb).save(fn)
            q=measure(rgb,cam);rows[arm][v]={'actualRGBSHA':sha(fn),'measurements':q,'actualBorderQualified':border_ok(rgb,arm),'qualified':border_ok(rgb,arm)and all(z['qualified']for z in q.values())}
    eligible=all(z['qualified']for x in rows.values()for z in x.values())
    actual[case]={'observations':rows,'actualCaseQualified':eligible}
    print(case,[(arm,v,sum(z['qualified']for z in x['measurements'].values()),x['qualified'])for arm,a in rows.items()for v,x in a.items()],'eligible',eligible,flush=True)
(D/'truth-private/author-target-lock.json').write_text(json.dumps(private,indent=2))
q={'protocolSHA':sha(D/'protocol.md'),'neutralPriorLockSHA':sha(D/'results/neutral-prior-lock.json'),'priorOnlySHA':sha(D/'prior-private/local-only.npz'),'actualCases':actual,'privateAuthorTargetLockSHA':sha(D/'truth-private/author-target-lock.json'),'actualQualifiedCases':sum(z['actualCaseQualified']for z in actual.values()),'cohortFitGate':sum(z['actualCaseQualified']for z in actual.values())>=2,'scope':'Actual original native source RGB at two actual calibrated resolutions, same physical source/view stations. Original stored author local target P/authored key private, no held rendering.'}
(D/'observations/observation-lock.json').write_text(json.dumps(q,indent=2));print('observations lock',sha(D/'observations/observation-lock.json'))
