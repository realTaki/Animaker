"""One independent fixed geometry-only candidate; never load author weight data."""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
from native_profiles import SOURCES,rings,dump
from assignment import hierarchy,sample_guide,scores,outcome
D=Path(__file__).resolve().parent;R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def run(mode):
    q=json.loads((D/'qualification.json').read_text())
    assert q['pass'];dest=D/'private'/f'predictions-{mode}.json';assert not dest.exists()
    results={};timing={}
    for name,(_,sh,mats)in SOURCES.items():
        rr,meta,data=rings(R,name);rr=[r for r in rr if r['rings']>=24]
        roots,p,ed,_=hierarchy(data['m'],mats)
        assert len(rr)==q['sources'][name]['qualified_chart_count'];c=[]
        start=time.process_time();wall=time.perf_counter()
        for r in rr:
            s=scores(sample_guide(r),p,ed,mode);c.append({'owner':r['owner'],'scores_mm':s.tolist(),**outcome(s)})
        timing[name]={'cpu_seconds':time.process_time()-start,'wall_seconds':time.perf_counter()-wall}
        assert not (set(data['m']._cache)&data['m'].forbidden)
        results[name]={'source_sha256':sh,'root_node_ids':roots,'native_weight_accessor_reads':0,'rows':c}
    dump(dest,{'mode':mode,'sources':results,'timing_guide_sample_and_scoring':timing})
    print('Frozen candidate',mode,'rows',sum(len(v['rows'])for v in results.values()),'hash',hashlib.sha256(dest.read_bytes()).hexdigest(),'scoring CPU',sum(x['cpu_seconds']for x in timing.values()))
if __name__=='__main__': run(sys.argv[1])
