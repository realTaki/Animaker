"""Actual unchanged pinned Three-Live strict validator once on source and candidate."""
from source import *
import subprocess,os
if __name__=='__main__':
 check_lock('candidate-freeze.sha256');assert S(CLI)==EXPECTED_CLI
 O=D/'official-validation';O.mkdir(exist_ok=False);out={};env={k:v for k,v in os.environ.items()if not k.startswith('THREE_LIVE_')}
 for role,v in SOURCE.items():
  out[role]={}
  for a,p in [('A',v['path']),('B',D/'candidates'/f'{role}.glb')]:
   t=time.monotonic();r=subprocess.run([str(CLI),'--limits-profile','strict','validate',str(p),'--json'],capture_output=True,timeout=180,env=env);dt=time.monotonic()-t
   f=O/f'{role}-{a}.json';f.write_bytes(r.stdout);(O/f'{role}-{a}.stderr').write_bytes(r.stderr);j=json.loads(r.stdout);out[role][a]={'actualInputSHA256':S(p),'actualReturncode':r.returncode,'actualWallSeconds':dt,'actualOriginalReportSHA256':S(f),'actualReport':j};print(role,a,j.get('valid'),r.returncode,dt,flush=True)
 dump(O/'receipt.json',{'scope':'Unchanged official Three-Live strict validator original role and B, no changed quotas or flags; preserve full original validity/errors. Compare all reports except timing/input path.','actualOfficialBinarySHA256':EXPECTED_CLI,'roles':out})
