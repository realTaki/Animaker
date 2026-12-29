"""Optional private reproduction with exact original source, no source modification.
Archived original source code and failure retained; replay adds documented missing PIL imports and path-only adapter."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(src/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
out.mkdir(parents=True,exist_ok=False);shutil.copy2(R/'protocol.md',out/'protocol.md');shutil.copy2(R/'receipts/transition-qualification.json',out/'transition-qualification.json');deps=R/'deps'
for n in ('model.py','qualify.py','study.py'):
 s=(R/'code'/n).read_text().replace('${ANIMAKE_HISTORICAL_REPO_ROOT}',str(repo)).replace('${ANIMAKE_AUTHORIZED_SIROINO_SOURCE_ROOT}',str(src))
 if n=='model.py':
  s=s.replace('sys.path[:0]=[str(S),','sys.path[:0]=['+repr(str(deps))+',')
  ls=s.splitlines();i=next(i for i,v in enumerate(ls)if v.startswith('from donor_probe import'));ls.insert(i+1,'import donor_probe;donor_probe.D=S');s='\n'.join(ls)+'\n'
 if n=='study.py':s=s.replace('from model import *','from model import *\nfrom PIL import ImageDraw,ImageFont')
 (out/n).write_text(s)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
subprocess.run([sys.executable,str(out/'qualify.py')],cwd=out,env=env,check=True)
assert sha(out/'source-qualification.json')==sha(R/'receipts/source-qualification.json')
names=['protocol.md','study.py','model.py','qualify.py','source-qualification.json','transition-qualification.json']
(out/'protocol.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in names)+''.join(f'{sha(p)}  {p}\n'for p in [deps/'donor_probe.py',deps/'inspect_fbx.py']+[repo/line.split()[1]for line in (R/'receipts/qa-deps.sha256').read_text().splitlines()]))
subprocess.run([sys.executable,str(out/'study.py')],cwd=out,env=env,check=True)
print('Private authorized source replay:',out)
