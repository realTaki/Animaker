"""Actual same pinned strict Three-Live validator; no changed limits."""
from source_qualified import *
import subprocess,os
CLI=Path('${ANIMAKE_PINNED_THREE_LIVE_VALIDATOR_ROOT}/three-live-cli');EXPECTED='776889c27ea298201d4336179a9a66ac2ebb4cedee2e311b1b142858ee0823ed'
assert S(CLI)==EXPECTED
O=D/'official-validation';O.mkdir(exist_ok=False);out={};env={k:v for k,v in os.environ.items()if not k.startswith('THREE_LIVE_')}
for role,v in SOURCE.items():
 out[role]={}
 for a,p in [('A',v['path']),('B',D/'candidates'/f'{role}.glb')]:
    t=time.monotonic();r=subprocess.run([str(CLI),'--limits-profile','strict','validate',str(p),'--json'],capture_output=True,timeout=180,env=env);dt=time.monotonic()-t
    f=O/f'{role}-{a}.json';f.write_bytes(r.stdout);(O/f'{role}-{a}.stderr').write_bytes(r.stderr);j=json.loads(r.stdout);out[role][a]={'actualInputSHA256':S(p),'actualReturncode':r.returncode,'actualWallSeconds':dt,'actualOriginalReportSHA256':S(f),'actualReport':j};print(role,a,j.get('valid'),r.returncode,dt,flush=True)
(O/'receipt.json').write_text(json.dumps({'scope':'Unchanged official Three-Live strict validator quotas; no relaxed flags, no artificial acceptance. Compare actual complete reports except timing/input path only.','actualOfficialBinarySHA256':S(CLI),'roles':out},indent=2)+'\n')
