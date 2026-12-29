"""Known source prior extraction only and actual neutral RGB final-gauge parity.
No original author target arrays written to the observations yet.
"""
from hand_model import *
S=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}/PC-source-private.npz')
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
a=np.load(S);P,F=a['P'],a['F'];names=list(a['morph_names']);d=np.stack([a['morphP'][names.index(k)]for k in KEYS]);assert P.shape==(8421,3)and F.shape==(16704,3)
np.savez_compressed(D/'prior-private/local-only.npz',P=P,F=F,D=d)
sc=json.loads((D/'neutral-resolution-qualification.json').read_text())
neutral={}
for arm,label in [('A','whole'),('B','close')]:
    neutral[arm]={}
    for v,pitch in VIEWS.items():
        # Actual source scout original neutral PNGs already captured; no need rerender.
        fn=D/f'neutral-{label}-{v}.png';rgb=np.asarray(Image.open(fn));cam=camera(arm,v)
        assert sha(fn)==sc['neutralViews'][label][v]['actualRGBSHA']
        q=measure(rgb,cam);assert border_ok(rgb,arm)
        assert all(x['qualified']for x in q.values())
        for k,z in q.items():
            s=sc['neutralViews'][label][v]['neutralMetrics'][k]
            assert z['physicalSlabColumns']==s['physicalSlabColumns']and z['actualVisibleColumns']==s['actualVisibleColumns']and z['observedOuterLowHighTotalThicknessMM']==s['observedOuterLowHighTotalThicknessMM']
        # Only exact existing neutral RGB copy to current results.
        out=D/f'results/neutral-{arm}-{v}.png';out.write_bytes(fn.read_bytes())
        neutral[arm][v]={'camera':cam.describe(),'actualRGBSHA':sha(out),'measurements':q}
        print(arm,v,'qualified',len(q),'mm per px',1000*cam.span/512)
rec={'priorOnlySHA':sha(D/'prior-private/local-only.npz'),'nativeSourceOriginalArraySHA':sha(S),'actualOriginalScoutSHA':sha(D/'neutral-resolution-qualification.json'),'actualNeutral':neutral,'dictionary':KEYS,'scope':'Actual original known-source native local key basis and previously captured neutral ordinary RGB images (same bytes and station arithmetic). No target observations/fit.'}
(D/'results/neutral-prior-lock.json').write_text(json.dumps(rec,indent=2));print('neutral priors lock',sha(D/'results/neutral-prior-lock.json'))
