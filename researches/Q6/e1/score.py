"""Frozen Q6/e1 RGB observations only; no image generation or HJT geometry."""
import argparse, hashlib, json, math, statistics as st, time
from pathlib import Path
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def median(xs): return st.median(xs)
def mean(xs): return st.fmean(xs)
def derive(panel,c):
    assert panel['sector'] in c['pose_sectors']
    if not panel['upright'] or not panel['full_body'] or panel['sector']=='uncertain':return {}
    W,H=panel['width'],panel['height']
    vals={}
    for k,axis in c['measurement_axis'].items():
        p=panel['observations'].get(k)
        if p is None:continue
        assert len(p)==2 and all(len(x)==2 for x in p), (panel['id'],k,p)
        a,b=p;assert all(isinstance(x,(float,int)) and math.isfinite(x) for x in (*a,*b))
        assert all(0<=x<W and 0<=y<H for x,y in p),(panel['id'],k,p,W,H)
        u,v=abs(a[0]-b[0]),abs(a[1]-b[1]);d={'x':u,'y':v,'euclidean':math.hypot(u,v)}[axis]
        if d>=2: vals[k]=d
    if 'height' not in vals:return {}
    return {k:math.log(vals[z['num']]/vals[z['den']]) for k,z in c['features'].items() if z['num'] in vals and z['den'] in vals}
def prototypes(query,anchor_groups,observed,c,keys):
    q=observed[query['id']];p={}
    for name,anchors in anchor_groups.items():
        p[name]={}
        for k in keys:
            ls=[observed[a['id']][k] for a in anchors if k in observed[a['id']] and (not c['features'][k]['sector'] or a['sector']==query['sector'])]
            if ls:p[name][k]=median(ls)
    common=[k for k in keys if k in q and all(k in v for v in p.values())]
    err={a:{k:abs(q[k]-b[k])/c['features'][k]['tol'] for k in common} for a,b in p.items()}
    groups={a:{g:median([xs[k] for k in common if c['features'][k]['group']==g]) for g in ('body','face','hair','clothes') if any(c['features'][k]['group']==g for k in common)} for a,xs in err.items()}
    return common,p,err,groups
def predict(query,anchor_groups,obs,c,arm):
    common,p,err,grp=prototypes(query,anchor_groups,obs,c,c['arms'][arm])
    minf=1 if arm=='B0' else c['baseline1_min_features'] if arm=='B1' else c['candidate_min_features']
    out={'id':query['id'],'arm':arm,'sector':query['sector'],'common_features':common,'group_distances':grp,'per_feature_distances':err,'distances':{},'decision':'abstain','reason':'insufficient_observable_features'}
    if len(common)<minf:return out
    if arm=='C' and any(len(x)<c['candidate_min_groups'] for x in grp.values()):out['reason']='insufficient_semantic_groups';return out
    ds={k:mean(list(grp[k].values()) if arm=='C' else list(err[k].values())) for k in p}
    out['distances']=ds
    if len(ds)==1:
        k=next(iter(ds));d=ds[k]
        if arm=='C':
            high=sum(x>c['max_distance'] for x in grp[k].values())
            if high>=2:out.update(decision='conflict',reason='multi_group_conflict')
            elif d<=c['max_distance']:out.update(decision='same',reason='inside_reference_bound')
            else:out['reason']='isolated_or_ambiguous_error'
        else:out.update(decision='same' if d<=c['max_distance'] else 'conflict',reason='absolute_distance')
        return out
    assert len(ds)==2
    a,b=sorted(ds,key=ds.get)
    margin=ds[b]-ds[a];out['margin']=margin
    if ds[a]>c['max_distance']:out['reason']='outside_both_reference_bounds';return out
    if margin<c['min_margin']:out['reason']='ambiguous_margin';return out
    if arm=='C':
        votes={g:grp[b][g]-grp[a][g] for g in grp[a]};out['votes']=votes
        if sum(v>=c['min_margin'] for v in votes.values())<2:out['reason']='insufficient_coherent_votes';return out
        if any(v<=-c['opposite_veto'] for v in votes.values()):out['reason']='strong_group_dissent';return out
    out.update(decision=a,reason='accepted');return out
def get_predictions(doc,c):
    groups=doc['datasets'];seen=set();out=[]
    for d in groups:
        ps=[p for g in d['anchors'].values() for p in g]+d['queries']
        assert len({p['id'] for p in ps})==len(ps) and not (seen & {p['id'] for p in ps})
        seen.update(p['id'] for p in ps)
        obs={p['id']:derive(p,c) for p in ps}
        for q in d['queries']:
            arms={a:predict(q,d['anchors'],obs,c,a) for a in ('B0','B1','C')}
            common,protos,_,_=prototypes(q,d['anchors'],obs,c,c['arms']['C'])
            # Held residual on same predeclared C observable features irrespective of chosen class.
            residual=None
            if len(protos)==2 and common:
                def resid(pr):return mean([abs(obs[q['id']][k]-pr[k])/c['features'][k]['tol'] for k in common])
                pooled={k:mean([p[k] for p in protos.values()]) for k in common}
                r={g:resid(p) for g,p in protos.items()}
                rp=resid(pooled)
                residual={'common_features':common,'pooled':rp,'family':r,'deployed_C':r.get(arms['C']['decision'],rp)}
            out.append({'dataset':d['id'],'kind':d['kind'],'query':q['id'],'arms':arms,'residual':residual})
    return out
def evaluate(pred,labels,c):
    # Only evaluated after prediction/label seals, no refit.
    rows=pred['rows'];by={}
    for r in rows:
        grp=by.setdefault(r['dataset'],{'kind':r['kind'],'n':0,'labelled':0,'unknown':0,'labels':{},'arms':{a:{'correct':0,'wrong':0,'abstain_labelled':0,'unknown_accepted':0,'unknown_abstained':0} for a in ('B0','B1','C')},'residual':[]})
        grp['n']+=1
        label='same' if r['kind']=='known_same' else labels.get(r['query'],'ambiguous')
        if label!='ambiguous':
            grp['labelled']+=1;grp['labels'][label]=grp['labels'].get(label,0)+1
        else:grp['unknown']+=1
        for a,v in r['arms'].items():
            z=grp['arms'][a];decision=v['decision']
            if label=='ambiguous':
                z['unknown_abstained' if decision=='abstain' else 'unknown_accepted']+=1
            else:z['abstain_labelled' if decision=='abstain' else 'correct' if decision==label else 'wrong']+=1
        if label!='ambiguous' and r['residual'] and label in r['residual']['family']:
            z=r['residual'];grp['residual'].append({'query':r['query'],'pooled':z['pooled'],'deployed_C':z['deployed_C'],'oracle':z['family'][label]})
    def agg(groups):
        return {'n':sum(g['n'] for g in groups),'labelled':sum(g['labelled'] for g in groups),'unknown':sum(g['unknown'] for g in groups),'arms':{a:{k:sum(g['arms'][a][k] for g in groups) for k in ('correct','wrong','abstain_labelled','unknown_accepted','unknown_abstained')} for a in ('B0','B1','C')}}
    helds=[g for g in by.values() if g['kind']=='held_ai']
    knowns=[g for g in by.values() if g['kind']=='known_same']
    held=agg(helds);known=agg(knowns)
    labels_total={}
    for g in helds:
        for k,n in g['labels'].items():labels_total[k]=labels_total.get(k,0)+n
    gate=c['held_candidate_gate']
    identifiable=len(labels_total)==2 and all(n>=gate['min_labelled_per_family'] for n in labels_total.values())
    ha,ka=held['arms'],known['arms'];hc=ha['C']['correct']+ha['C']['wrong']
    rs=[r for g in helds for r in g['residual']]
    pooled=mean([x['pooled'] for x in rs]) if rs else None;deployed=mean([x['deployed_C'] for x in rs]) if rs else None
    gain=(pooled-deployed)/pooled if pooled is not None and pooled>0 else None
    gates={'independent_styles_labelable':identifiable,'correct_advantage':ha['C']['correct']>=max(ha['B0']['correct'],ha['B1']['correct'])+gate['min_correct_advantage'],'wrong_nonincrease':ha['C']['wrong']<=min(ha['B0']['wrong'],ha['B1']['wrong']),'labelled_coverage':held['labelled']>0 and hc/held['labelled']>=gate['min_labelled_coverage'],'known_false_alarm_nonincrease':known['labelled']>0 and ka['C']['wrong']<=min(ka['B0']['wrong'],ka['B1']['wrong']),'known_same_coverage':known['labelled']>0 and ka['C']['correct']/known['labelled']>=gate['min_same_control_coverage'],'pooled_reduction':gain is not None and gain>=gate['min_pooled_gain']}
    return {'datasets':by,'held_ai':held,'known_same':known,'held_labels':labels_total,'held_residual':{'n':len(rs),'pooled':pooled,'deployed_C':deployed,'oracle':mean([x['oracle'] for x in rs]) if rs else None,'relative_gain':gain},'gates':gates,'disposition':'not_identifiable' if not identifiable else 'scoped_pass' if all(gates.values()) else 'negative'}
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['predict','evaluate']);p.add_argument('--config',required=True);p.add_argument('--measurements');p.add_argument('--predictions');p.add_argument('--labels');p.add_argument('--out',required=True);a=p.parse_args();c=load(a.config);t=time.perf_counter()
    if a.action=='predict':
        d=load(a.measurements);o={'config_sha256':sha(a.config),'measurements_sha256':sha(a.measurements),'rows':get_predictions(d,c)}
    else:
        pr=load(a.predictions);assert sha(a.config)==pr['config_sha256'];o={'config_sha256':sha(a.config),'prediction_sha256':sha(a.predictions),'labels_sha256':sha(a.labels),'result':evaluate(pr,load(a.labels)['labels'],c)}
    o['seconds']=time.perf_counter()-t;save(a.out,o);print(sha(a.out))
if __name__=='__main__':main()
