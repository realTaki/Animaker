"""Independent frozen arithmetic and finite geometry readback; no candidate output or tuning."""
import os,json,itertools,hashlib,subprocess
from pathlib import Path
import numpy as np
from native_profiles import SOURCES,rings,dump
from assignment import hierarchy,sample_guide
D=Path(__file__).resolve().parent;R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def independent_scores(points,root,edges):
    scalarA=[];scalarB=[]
    for p,ed in zip(root,edges):
        scalarA.append(1000*np.sqrt(np.sum((points-p)**2)/len(points)))
        candidates=[]
        for aa,bb in ed:
            ab=bb-aa;loss=[]
            dot=(points-aa)@ab/(ab@ab);x=aa+np.minimum(1,np.maximum(0,dot))[:,None]*ab
            candidates.append(np.linalg.norm(points-x,axis=1))
        scalarB.append(1000*np.sqrt(np.sum(np.min(np.asarray(candidates),axis=0)**2)/len(points)))
    return scalarA,scalarB
def check():
    subprocess.run(['sha256sum','-c','prediction-freeze.sha256'],cwd=D,check=True)
    result=json.loads((D/'result.json').read_text());private=json.loads((D/'private'/'author-evaluator.json').read_text());counts=0;maxerr=0.;pooled=[]
    for name,(_,_,mats)in SOURCES.items():
        rr,_,d=rings(R,name);rows={r['owner']:r for r in rr if r['rings']>=24};roots,p,e,_=hierarchy(d['m'],mats)
        data=private['rows'][name];assert len(rows)==len(data)
        for r in data:
            A,B=independent_scores(sample_guide(rows[r['owner']]),p,e)
            for mode,s in [('A',A),('B',B)]:
                delta=float(np.max(np.abs(np.array(s)-np.array(r[mode]['scores_mm']))));maxerr=max(maxerr,delta);assert delta<1e-8;counts+=len(s)
                order=sorted(range(len(s)),key=lambda k:(s[k],k));assert order[0]==r[mode]['label'] and (s[order[1]]-s[order[0]]>=1)==r[mode]['decisive'];counts+=2
            w=r['truth']['weight_group_fractions'];hair=sum(w[1:]);dom=max(w[1:])/hair if hair else 0.;label=w[1:].index(max(w[1:])) if hair>=.25 and dom>=.9 else None
            assert label==r['truth']['true_label'] and abs(sum(w)-1)<1e-10;counts+=2
        pooled+=data
    checkblocks=[(name,private['rows'][name],result['sources'][name])for name in SOURCES]+[('aggregate',pooled,result['aggregate'])]
    for _,data,z in checkblocks:
        # Separate straightforward literal count, no import evaluator.
        labels=[r for r in data if r['truth']['true_label']is not None]
        c=[r for r in labels if r['A']['decisive'] and r['B']['decisive']]
        risk=[r for r in c if r['A']['label']!=r['B']['label']]
        assert [len(data),len(labels),len(c),len(risk)]==[z[k]for k in ('total','author_eligible','common_decisive_author_eligible','risk_author_eligible')];counts+=4
        for mode in 'AB':
            for dat,k,t in [(labels,'all_author_top1_correct','all_author_top1_acc'),(c,'common_decisive_correct','common_decisive_acc'),(risk,'risk_correct','risk_acc')]:
                h=sum(r[mode]['label']==r['truth']['true_label']for r in dat);assert h==z[mode][k] and (h/len(dat)if dat else None)==z[mode][t];counts+=2
        for x,y,k in [(1,1,'both_correct'),(1,0,'A_only_correct'),(0,1,'B_only_correct'),(0,0,'both_wrong')]:
            h=sum((r['A']['label']==r['truth']['true_label'])==bool(x) and (r['B']['label']==r['truth']['true_label'])==bool(y)for r in c);assert h==z['paired_common'][k];counts+=1
    dump(D/'independent-aggregate.json',{'exact_checks':counts,'failures':0,'max_independent_score_difference_mm':maxerr,'scope':'Independent native geometry distance score reproduction (no candidate output), stored original source weight-group sums/labels arithmetic and all paired accuracy counts; not another timed estimator trial.'})
    print('Independent frozen checks',counts,'max score delta mm',maxerr)
if __name__=='__main__':check()
