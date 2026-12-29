"""Same exact existing official Three-Live binary and strict unchanged quota profile."""
from pathlib import Path
import json,subprocess,time,os,hashlib
from glb import SOURCE,S
D=Path(__file__).parent;CLI=Path('${ANIMAKE_LOCKED_THREE_LIVE_ROOT}/three-live-cli');EXPECTED='776889c27ea298201d4336179a9a66ac2ebb4cedee2e311b1b142858ee0823ed'
assert S(CLI)==EXPECTED
O=D/'official-validation';O.mkdir(exist_ok=False);results={}
# Explicit strict resource profile; no relaxed limit overrides or ambient THREE_LIVE_*.
env={k:v for k,v in os.environ.items()if not k.startswith('THREE_LIVE_')}
for role,v in SOURCE.items():
 results[role]={}
 for arm,path in [('A',v['path']),('B',D/'candidates'/(role+'.glb'))]:
  t=time.monotonic();p=subprocess.run([str(CLI),'--limits-profile','strict','validate',str(path),'--json'],capture_output=True,timeout=180,env=env);dt=time.monotonic()-t
  a=O/f'{role}-{arm}.json';a.write_bytes(p.stdout);(O/f'{role}-{arm}.stderr').write_bytes(p.stderr)
  j=json.loads(p.stdout)
  results[role][arm]={'actualInputSHA256':S(path),'actualReturncode':p.returncode,'actualSeconds':dt,'actualReportSHA256':S(a),'actualReport':j,'actualCommand':['--limits-profile','strict','validate','<actual local GLB>','--json']}
  print(role,arm,'rc',p.returncode,'valid',j.get('valid'),'wall',dt,flush=True)
(O/'receipt.json').write_text(json.dumps({'actualOfficialBinarySHA256':S(CLI),'scope':'Official strict unchanged quotas, no bypass or relaxed profile. Actual complete original and optimized native role reports retained, other diagnostics not hidden.','actualRoles':results},indent=2)+'\n')
