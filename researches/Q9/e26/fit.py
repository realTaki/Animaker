"""Dense and sparse matched real body local function inverse. Reads only local-only P/F and RGBs.
No actual global authored target P, native global key values, true held images or ordinary native GLB.
"""
from body_model import *
from section_measurements import *
from scipy.optimize import lsq_linear
from PIL import Image
import time
assert not (D/'results/candidate-freeze.json').exists()
ob=json.loads((D/'observations/observation-lock.json').read_text())
assert ob['protocolSHA']==sha(D/'protocol.md')and ob['priorOnlySHA']==sha(D/'prior-private/local-only.npz')
assert ob['actualNeutralRosterSHA']==sha(D/'results/neutral-section-roster.json')
a=np.load(D/'prior-private/local-only.npz');assert set(a.files)=={'P','F','groupD'}
P,F,G=a['P'],a['F'],a['groupD'];assert G.shape==(3,8,8421,3)
neutral=json.loads((D/'results/neutral-section-roster.json').read_text())['actualNeutralMeasurementsPx']
def state(kind,w):
    return P if kind is None else group_positions(P,G[CLASSES.index(kind)],w)
def forward(kind,w):
    p=state(kind,w);rgb=[render(p,F,y)for y in TRAIN];m=[rgb_mask(x)for x in rgb]
    return measured(*m,'A')
t=time.perf_counter();bank=[{'kind':None,'uniform':0.,'w':np.zeros(8),'m':forward(None,np.zeros(8))}]
assert bank[0]['m']==neutral
for k in CLASSES:
    for s in (.5,1.):
        w=np.full(8,s);bank.append({'kind':k,'uniform':s,'w':w,'m':forward(k,w)})
bankTime=time.perf_counter()-t
# Actual original common neutral source dictionary held independent of targets. No hidden all-preset basis.
CF=D/'results/candidates-private';CF.mkdir();results=[]
for case,source in ob['actualSourceCases'].items():
    assert source['allQualified'],'source acquisition gate refused'
    ms=[]
    for y in TRAIN:
        f=D/f'observations/{case}-{y}.png';assert sha(f)==source['views'][str(y)]['rgbSHA']
        ms.append(rgb_mask(np.asarray(Image.open(f))))
    obs=measured(*ms,'A');assert obs==source['actualMeasuredEndpointsPx']
    row={'case':case,'arms':[]}
    for arm in 'AB':
        t0=time.perf_counter();keys=fixed_keys(obs,neutral,arm);assert keys==source['qualifiedDenseKeys' if arm=='A' else 'qualifiedSparseKeys']
        bankRows=[(float((f:=residual(q['m'],obs,keys))@f),q)for q in bank]
        order=sorted(bankRows,key=lambda z:z[0]);first=order[0];k=first[1]['kind'];w=first[1]['w'].copy()
        if k is None:k=next(q['kind']for _,q in order if q['kind'] is not None)
        f=residual(first[1]['m'],obs,keys)
        n=0;trace=[];diag=0
        def V(w,diagnostic=False):
            global n,diag
            if diagnostic:diag+=1
            else:n+=1
            return residual(forward(k,w),obs,keys)
        def J(w,f,diagnostic=False):
            result=np.empty((len(f),len(w)));h=.1
            for j,s in enumerate(w):
                if h<=s<=1-h:
                    x=w.copy();x[j]+=h;y=w.copy();y[j]-=h;result[:,j]=(V(x,diagnostic)-V(y,diagnostic))/(2*h)
                elif s<h:
                    x=w.copy();x[j]+=h;result[:,j]=(V(x,diagnostic)-f)/h
                else:
                    x=w.copy();x[j]-=h;result[:,j]=(f-V(x,diagnostic))/h
            return result
        def R(f,w):return np.r_[f,.02*w]
        for it in range(8):
            if 7+n+20>147:break
            jac=J(w,f);r=R(f,w);ls=lsq_linear(np.vstack([jac,.02*np.eye(8)]),-r,bounds=(-w,1-w),method='bvls',tol=1e-10,max_iter=100)
            assert ls.success
            before=float(r@r);trials=[]
            for step in (1.,.5,.25,.125):
                q=np.clip(w+ls.x*step,0.,1.);g=V(q);rr=R(g,q);trials.append((float(rr@rr),step,q,g))
            best=min(trials,key=lambda z:z[0]);objective,step,q,g=best
            trace.append({'iteration':it,'before':before,'afterBest':objective,'step':step,'accepted':before-objective>1e-8,'trialObjectives':[(a,b)for a,b,_,_ in trials]})
            if before-objective<=1e-8:break
            w,f=q,g
        assert 7+n<=147
        j=J(w,f,True);sv=np.linalg.svd(j,compute_uv=False)
        p=CF/f'{case}-{arm}-P.npy';np.save(p,state(k,w));actual=forward(k,w)
        rec={'arm':arm,'class':k,'initialBestBankKind':first[1]['kind'],'initialUniform':first[1]['uniform'],'initialDataObjective':first[0],'nextBankMargin':order[1][0]-first[0],
             'bankAllScores':[{'class':q['kind'],'uniform':q['uniform'],'dataScore':score}for score,q in order],
             'w':w.tolist(),'nativeLocalShapeWeights':weights_for_class(k,w),'actualStationRows':keys,'actualScalarCount':2*sum(map(len,keys.values())),'fitPairedCalls':n,'sharedBankCharged':7,'maxPairedCalls':147,'postFitRankCalls':diag,'finalDataObjective':float(f@f),'actualFinalMeasurementsPx':actual,'candidateSHA':sha(p),
             'dataSingularValues':sv.tolist(),'dataEffectiveRankRelative1e5':int((sv>sv[0]*1e-5).sum())if sv[0]>0 else 0,'elapsedSec':time.perf_counter()-t0,'iterationTrace':trace}
        row['arms'].append(rec);print(case,arm,k,np.round(w,4),'data',round(rec['finalDataObjective'],5),'calls',7+n,'rank',rec['dataEffectiveRankRelative1e5'],'sec',round(rec['elapsedSec'],1),flush=True)
    results.append(row)
out={'protocolSHA':sha(D/'protocol.md'),'observationLockSHA':sha(D/'observations/observation-lock.json'),'priorOnlySHA':sha(D/'prior-private/local-only.npz'),'fitCodeSHA':sha(D/'fit.py'),'commonBankActualPhysicalRuntimeSec':bankTime,
     'commonSevenActualForwardMeasurements':[{'class':q['kind'],'uniform':q['uniform'],'measurements':q['m']}for q in bank],'actualCases':results,'scope':'Only fixed ordinary RGB source measurements, known local regional source-only bank and neutral source mesh P/F. No original global key arrays, author target truth P/weights or held files accessed.'}
(D/'results/candidate-freeze.json').write_text(json.dumps(out,indent=2));print('candidate freeze',sha(D/'results/candidate-freeze.json'),flush=True)
