"""Read actual source geometry + rig only, and record aggregate admission, not labels/predictions."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from native_profiles import SOURCES,rings,dump
from assignment import hierarchy,sample_guide,scores,outcome
D=Path(__file__).resolve().parent
R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
rows={}
for name,(_,sha,mats)in SOURCES.items():
    rr,meta,data=rings(R,name);rr=[r for r in rr if r['rings']>=24]
    roots,p,ed,_=hierarchy(data['m'],mats)
    c=[(outcome(scores(sample_guide(r),p,ed,'A')),outcome(scores(sample_guide(r),p,ed,'B')))for r in rr]
    decisive=sum(a['decisive'] and b['decisive'] for a,b in c)
    risk=sum(a['decisive'] and b['decisive'] and a['label']!=b['label']for a,b in c)
    assert not (set(data['m']._cache)&data['m'].forbidden)
    rows[name]={**meta,'source_sha256':sha,'known_native_roots':len(roots),'finite_chain_edge_count':sum(map(len,ed)),'finite_chain_min_edges':min(map(len,ed)),'qualified_chart_count':len(rr),'common_decisive_count':decisive,'geometry_disagreement_risk_count':risk,'A_decisive':sum(a['decisive']for a,b in c),'B_decisive':sum(b['decisive']for a,b in c)}
    print(name,rows[name],flush=True)
g=[all(v['known_native_roots']>=3 and v['finite_chain_min_edges']>=1 for v in rows.values()),all(v['weight_accessor_reads']==0 and v['shared_exact_rest_duplicate_max_m']<=1e-8 for v in rows.values()),sum(v['qualified_chart_count']for v in rows.values())>=30 and all(v['qualified_chart_count']>=8 for v in rows.values()),sum(v['geometry_disagreement_risk_count']for v in rows.values())>=10 and sum(v['geometry_disagreement_risk_count']>=3 for v in rows.values())>=2,sum(v['common_decisive_count']for v in rows.values())>=25 and all(v['common_decisive_count']>=5 for v in rows.values())]
dump(D/'qualification.json',{'scope':'Geometry-only restricted real source aggregate; no target native W read and no prediction vectors persisted. Outcome-derived risk only, no authored labels.','sources':rows,'gates':g,'pass':all(g)})
print('source qualification',g,flush=True)
