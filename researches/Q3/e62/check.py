"""Recompute summary and policy gates from saved per-view measurements."""
from pathlib import Path
import json, math
r=json.loads(Path(__file__).with_name('result.json').read_text())
assert len(r['native_keys'])==len(set(r['native_keys']))==6
assert sum(r['triangles'])==1816 and r['single_view_points']==36
assert len(r['overlaps'])==r['pair_depths']==13
for k,s in r['summary'].items():
    assert s['new_pairs']==s['new_between_test_locks']+s['new_with_fixed_back_hair']
    macro=[]
    for v in r['views']:
        x=[i for i in v[k]['owners'] if i is not None]
        assert all(0<=i<=1 for i in x) and all(m is not None or size==0 for m,size in zip(v[k]['owners'],v['pixels_per_owner']))
        mean=sum(x)/len(x); assert math.isclose(mean,v[k]['macro']);macro.append(mean)
    assert math.isclose(sum(macro)/len(macro),s['macro'])
a,b=r['summary']['A'],r['summary']['B']
assert r['gates']=={'macro_gain':b['macro']>a['macro'],'per_view_noninferior':min(v['B']['macro']-v['A']['macro'] for v in r['views'])>=-.005,'rms_lower':b['rms_mm']<a['rms_mm'],'new_crossing_not_worse':b['new_pairs']<=a['new_pairs']}
assert r['passes_all']==all(r['gates'].values())
print('PASS — native identities, panel aggregation, crossing partitions, frozen decision')
