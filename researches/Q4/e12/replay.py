"""Optional authorized private replay on exact original source; source-safe archived scientific scripts remain unchanged."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
assert sha(src/'private/Sick_v1.1.zip')=='6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8'
out.mkdir(parents=True,exist_ok=False);shutil.copy2(R/'protocol.md',out/'protocol.md');deps=R/'deps'
for p in (R/'code').glob('*.py'):
 text=p.read_text().replace('${ANIMAKE_HISTORICAL_REPO_ROOT}',str(repo)).replace('${ANIMAKE_AUTHORIZED_NATIVE_SOURCE_ROOT}',str(src))
 # Import owner code exact from archived dependencies, instead of relying on target host source helper copies.
 if p.name=='alpha_model.py':text=text.replace("sys.path[:0]=['"+str(src)+"',str(R)]","sys.path[:0]=["+repr(str(deps))+",str(R)]")
 else:text=text.replace('sys.path[:0]=[str(S),str(R)]','sys.path[:0]=['+repr(str(deps))+',str(R)]')
 (out/p.name).write_text(text)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
run('qualify.py');run('qualify_controls.py')
for p in ('source-rig-qualification.json','source-controls-qualification.json'):
 assert sha(out/p)==sha(R/'receipts'/p),p
names=['protocol.md','study.py','qualify.py','qualify_controls.py','source-rig-qualification.json','source-controls-qualification.json','alpha_model.py']
(out/'protocol.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in names)+''.join(f'{sha(p)}  {p}\n'for p in [deps/'donor_probe.py',deps/'inspect_fbx.py',repo/'base/qa/render_views.py',repo/'base/qa/strict_crossing_gate.py']))
run('study.py')
print('Private actual authorized replay:',out)
