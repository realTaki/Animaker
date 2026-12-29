"""Source native key endpoint symmetry, no interpolated pose sampling."""
from source import *
m,z=read_source();r={}
for name in cfg()['clips']:
    a=m.clip(name);v=[]
    for ch in a['channels']:
       s=a['samplers'][ch['sampler']];x=m.array(s['output']);v.append({'node':ch['target']['node'],'path':ch['target']['path'],'nativeFirstAndLastRawValuesEqual':x[0].tobytes()==x[-1].tobytes(),'nativeFirstValueSHA256':digest(x[0]),'nativeLastValueSHA256':digest(x[-1])})
    r[name]=v
assert all(x['nativeFirstAndLastRawValuesEqual']for v in r.values()for x in v)
(D/'source-endpoint-symmetry.json').write_text(json.dumps({'scope':'Source key metadata only, native LINEAR out-and-back first/last stored rotation raw values equal; no held or proxy poses evaluated. Temporal event coverage differs from unique physical state coverage.','sourceSHA256':EXPECT['native'],'clips':r},indent=2)+'\n')
