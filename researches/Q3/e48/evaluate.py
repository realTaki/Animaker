"""Native author W evaluator. Requires already frozen both prediction bytes. No candidate refit."""
import os,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from posed_glb import PosedGLB
from native_profiles import SOURCES,rings,dump,sha
from assignment import hierarchy
D=Path(__file__).resolve().parent;R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def rate(num,den):return num/den if den else None
def truth(name):
    rr,meta,d=rings(R,name);rr=[r for r in rr if r['rings']>=24]
    path=R/SOURCES[name][0]; assert sha(path)==SOURCES[name][1]
    m=PosedGLB(path);roots,_,_,root_of=hierarchy(m,SOURCES[name][2]);parts={p.name:p for p in m.parts()}
    primitives={nm:(n,p)for n,_,nm,p in m.surfaces()}
    Q=d['Q'];F=d['F'];own=d['face_owners'];weights=np.zeros((len(Q),len(roots)+1))
    maxerr=0.;minsum=float('inf');maxsum=0.;numsets=set()
    for raw in d['raw']:
        n,p=primitives[raw['prim']];assert n==raw['node'];a=p['attributes'];u=raw['raw_ids']
        sets=range(sum(k.startswith('JOINTS_')for k in a));numsets.add(len(sets))
        j=np.hstack([m.array(a[f'JOINTS_{s}'])[u]for s in sets]).astype(int); w=np.hstack([m.array(a[f'WEIGHTS_{s}'])[u]for s in sets]).astype(float)
        assert len(j)==len(w)==len(u) and np.isfinite(w).all() and np.min(w)>=0 and np.min(w.sum(1))>0
        minsum=min(minsum,float(np.min(w.sum(1))));maxsum=max(maxsum,float(np.max(w.sum(1))));w/=w.sum(1,keepdims=True)
        skin=m.doc['skins'][m.nodes[n]['skin']];nodes=np.array(skin['joints']);assert j.min()>=0 and j.max()<len(nodes)
        grp=np.array([[root_of(int(z))+1 for z in row]for row in nodes[j]])
        b=np.zeros((len(u),len(roots)+1));np.add.at(b,(np.arange(len(u))[:,None],grp),w)
        ix=slice(raw['offset'],raw['offset']+raw['len']);weights[ix]=b
        z=parts[raw['prim']].points[u];maxerr=max(maxerr,float(np.max(np.linalg.norm(z-Q[ix],axis=1))))
    assert np.allclose(weights.sum(1),1.,rtol=0,atol=1e-12)
    v=Q[F];area=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)*.5;fw=weights[F].mean(1)
    rows={}
    for r in rr:
        k=r['owner'];ch=own==k;assert ch.sum()==r['T'] and area[ch].sum()>0
        b=(fw[ch]*area[ch,None]).sum(0)/area[ch].sum();hair=float(b[1:].sum());c=int(np.argmax(b[1:]));dom=float(b[1+c]/hair)if hair>0 else 0.
        rows[k]={'weight_group_fractions':b.tolist(),'hair_group_fraction':hair,'native_dominance':dom,'true_label':c if hair>=.25 and dom>=.90 else None,'reason':'dominant'if hair>=.25 and dom>=.90 else ('insufficient_hair_root_mass'if hair<.25 else'mixed_declared_roots')}
    return roots,rows,{'max_actual_author_skinned_neutral_delta_mm':maxerr*1000,'native_weight_sum_before_normalization_min':minsum,'native_weight_sum_before_normalization_max':maxsum,'num_original_weight_sets':sorted(numsets),'roots':len(roots),'eligible_charts':len(rows)}
def counts(rows):
    lab=[r for r in rows if r['truth']['true_label']is not None];non=[r for r in rows if r['truth']['true_label']is None];primary=[r for r in lab if r['common_decisive']];risk=[r for r in primary if r['risk']]
    out={'total':len(rows),'author_eligible':len(lab),'author_nonlabel':len(non),'nonlabel_mass_insufficient':sum(r['truth']['reason']=='insufficient_hair_root_mass'for r in non),'nonlabel_root_mixed':sum(r['truth']['reason']=='mixed_declared_roots'for r in non),'common_decisive_all':sum(r['common_decisive']for r in rows),'common_decisive_author_eligible':len(primary),'risk_all':sum(r['risk']for r in rows),'risk_author_eligible':len(risk),'true_label_root_occupancy':len(set(r['truth']['true_label']for r in lab))}
    for mode in ('A','B'):
        hit=lambda r:r[mode]['label']==r['truth']['true_label']
        k=sum(hit(r)for r in primary);j=sum(hit(r)for r in risk);alltop=sum(hit(r)for r in lab)
        out[mode]={'decisive_all':sum(r[mode]['decisive']for r in rows),'decisive_author_eligible':sum(r[mode]['decisive']for r in lab),'nonlabel_confident':sum(r[mode]['decisive']for r in non),'nonlabel_confident_rate':rate(sum(r[mode]['decisive']for r in non),len(non)),'all_author_top1_correct':alltop,'all_author_top1_incorrect':len(lab)-alltop,'all_author_top1_acc':rate(alltop,len(lab)),'common_decisive_correct':k,'common_decisive_acc':rate(k,len(primary)),'risk_correct':j,'risk_acc':rate(j,len(risk)),'eligible_decisive_correct':sum(r[mode]['decisive'] and hit(r)for r in lab),'eligible_decisive_wrong':sum(r[mode]['decisive'] and not hit(r)for r in lab),'eligible_abstain':sum(not r[mode]['decisive']for r in lab)}
    out['paired_common']={k:sum((r['A']['label']==r['truth']['true_label'],r['B']['label']==r['truth']['true_label'])==v for r in primary)for k,v in [('both_correct',(True,True)),('A_only_correct',(True,False)),('B_only_correct',(False,True)),('both_wrong',(False,False))]}
    return out
def run():
    subprocess.run(['sha256sum','-c','prediction-freeze.sha256'],cwd=D,check=True)
    a,b=[json.loads((D/'private'/f'predictions-{m}.json').read_text())for m in 'AB'];assert not (D/'private'/'author-evaluator.json').exists()
    qual=json.loads((D/'qualification.json').read_text());per={};rows_all=[];custody={};details={}
    for name in SOURCES:
        roots,t,c=truth(name);custody[name]=c;aa=a['sources'][name];bb=b['sources'][name]
        assert roots==aa['root_node_ids']==bb['root_node_ids'] and aa['native_weight_accessor_reads']==bb['native_weight_accessor_reads']==0
        assert len(t)==len(aa['rows'])==len(bb['rows']);lookup=[{r['owner']:r for r in p['rows']}for p in (aa,bb)];assert set(lookup[0])==set(lookup[1])==set(t)
        rows=[]
        for k in sorted(t):
            x,y=lookup[0][k],lookup[1][k];cd=x['decisive'] and y['decisive']
            rows.append({'owner':k,'A':x,'B':y,'common_decisive':cd,'risk':cd and x['label']!=y['label'],'truth':t[k]})
        v=counts(rows);assert v['common_decisive_all']==qual['sources'][name]['common_decisive_count'] and v['risk_all']==qual['sources'][name]['geometry_disagreement_risk_count'];per[name]=v;rows_all.extend(rows);details[name]=rows
    allc=counts(rows_all)
    dif=lambda v,key:None if v['A'][key]is None else v['B'][key]-v['A'][key]
    g=[all(c['max_actual_author_skinned_neutral_delta_mm']<=.001 for c in custody.values()),allc['common_decisive_author_eligible']>=24 and all(v['common_decisive_author_eligible']>=5 for v in per.values()) and allc['risk_author_eligible']>=9 and sum(v['risk_author_eligible']>=2 for v in per.values())>=2,dif(allc,'risk_acc')is not None and dif(allc,'risk_acc')>=.15,dif(allc,'common_decisive_acc')is not None and dif(allc,'common_decisive_acc')>=-.02,all(dif(v,'common_decisive_acc')is not None and dif(v,'common_decisive_acc')>=-.15 for v in per.values()),allc['author_nonlabel']==0 or dif(allc,'nonlabel_confident_rate')<=.10]
    dump(D/'private'/'author-evaluator.json',{'rows':details,'custody':custody})
    dump(D/'result.json',{'scope':'Native measured guide to declared hair dynamic root classifier, geometry-only; exact original author weight area-conditional held label; no automatic semantic artist lock, actual skin estimation or motion validation.','sources':per,'aggregate':allc,'custody':custody,'timing_guide_sample_and_scoring':{'A':a['timing_guide_sample_and_scoring'],'B':b['timing_guide_sample_and_scoring']},'gates_prelocked':g,'strict_pass':all(g),'prediction_freeze_sha256':sha(D/'prediction-freeze.sha256')})
    print('aggregate',json.dumps(allc),'gates',g,flush=True)
if __name__=='__main__':run()
