"""Optional authorized private source replay; input source original assets are not distributed."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys,json
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve() for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
assert sha(src/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
out.mkdir(parents=True,exist_ok=False);shutil.copy2(R/'protocol.md',out/'protocol.md');deps=R/'deps'
for p in (R/'code').glob('*.py'):
 s=p.read_text().replace('${ANIMAKE_HISTORICAL_REPO_ROOT}',str(repo)).replace('${ANIMAKE_AUTHORIZED_SIROINO_SOURCE_ROOT}',str(src))
 if p.name=='model.py':
  s=s.replace('sys.path[:0]=[str(S)', 'sys.path[:0]=['+repr(str(deps)))
  ls=s.splitlines();i=next(i for i,v in enumerate(ls)if v.startswith('from donor_probe import'));ls.insert(i+1,'import donor_probe;donor_probe.D=S');s='\n'.join(ls)+'\n'
 (out/p.name).write_text(s)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
# Qualification/calibration only first; original source-known fields are read and exact checked.
run('qualify.py')
assert json.loads((out/'source-qualification.json').read_text())==json.loads((R/'receipts/source-qualification.json').read_text())
names=['protocol.md','model.py','qualify.py','acquire.py','fit.py','evaluate.py','source-qualification.json']
(out/'protocol.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in names)+''.join(f'{sha(p)}  {p}\n'for p in [deps/'donor_probe.py',deps/'inspect_fbx.py',repo/'base/qa/render_views.py',repo/'base/qa/strict_crossing_gate.py']))
run('acquire.py');run('fit.py')
if (out/'frozen/freeze.json').is_file():run('evaluate.py')
print('Private authorized source replay:',out)
