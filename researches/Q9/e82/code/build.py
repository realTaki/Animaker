"""One candidate construction on original known native source. Freeze all original-bank copies before held output."""
from source import *
from bank import Bank,pack
import subprocess,time
subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
q=json.loads((D/'source-qualification.json').read_text());out=D/'frozen';out.mkdir(exist_ok=False);rows={}
for k in CASES:
 s=source(k);assert metadata_summary(s)==q['sourceCases'][k];z={}
 for a in ('A','B'):
  t=time.monotonic();data=pack(s,intern=(a=='B'));p=out/f'{k}-{a}.bank';p.write_bytes(data);enc=time.monotonic()-t;t=time.monotonic();r=Bank(p.read_bytes())
  assert r.names==[x['name']for x in s['records']]and r.header['nativeSourceAttrs']==s['attrs']and r.header['sourceClipBindings']==s['clips']
  for i,(rr,pp)in enumerate(zip(s['records'],s['payloads'])):
   x,f,w=r.get(i);assert x==rr and tuple(bytes(b)for b in f)==pp[0]and bytes(w)==pp[1]
  # Native per-channel fields exactly verified on reload; semantically distinct labels and weight slots not coalesced.
  z[a]={'fileSHA':hf(p),'fileBytes':p.stat().st_size,'actualDataPoolBytes':len(r.pool),'metadataAndHeaderBytes':len(data)-len(r.pool),'actualDistinctFieldRefTriples':len({tuple(tuple(x)for x in v['fieldRefs'])for v in r.rows}),'actualIndependentFullWeightRefs':len({tuple(v['fullWeightsRef'])for v in r.rows}),'allActualNativeSourceRecordsExact':True,'encodeWriteSeconds':enc,'readAndExactVerifySeconds':time.monotonic()-t}
 assert z['A']['actualDistinctFieldRefTriples']==len(s['records'])and z['B']['actualDistinctFieldRefTriples']==q['sourceCases'][k]['actualUniquePayloadCount']
 rows[k]=z;print(k,z,flush=True)
p=out/'freeze.json';wr(p,{'protocolSHA':hf(D/'protocol.md'),'sourceQualificationSHA':hf(D/'source-qualification.json'),'actualCandidates':rows,'noHeldOutputBeforeFreeze':True});print('freeze',hf(p))
