"""Optional private exact source replay. No network/source upload or canonical repo mutation."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_AKANE_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
assert sha(src/'private/akane_ver1.0.zip')=='eedd44f313915ebec25be135aa33c0844433b257324f0f07999a202914560518'
out.mkdir(parents=True,exist_ok=False)
shutil.copy2(R/'protocol.md',out/'protocol.md')
for p in (R/'code').glob('*.py'):shutil.copy2(p,out/p.name)
env=dict(os.environ,ANIMAKE_Q4E10_SRC=str(src),ANIMAKE_Q4E10_REPO=str(repo),ANIMAKE_Q4E10_DEPS=str(R/'deps'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):return subprocess.run([sys.executable,str(out/n)],cwd=out,env=env)
for n in ('qualify.py','render_dev.py','ear_model.py'):run(n).check_returncode()
# Adapter and dev timing may differ; lock exact actual source code/receipts in replay environment.
names=['protocol.md','qualify.py','render_dev.py','ear_model.py','acquire.py','fit.py','source-rig-qualification.json','source-render-qualification.json','renderer-dev-parity.json']
(out/'protocol.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in names))
r=run('acquire.py')
if r.returncode:
 # Exact original NumPy bool serialization failure after all actual source arrays/images persisted.
 run('recover_acquisition_lock.py').check_returncode()
run('fit.py').check_returncode()
r=run('evaluate.py')
if r.returncode:run('recover_evaluation_receipt.py').check_returncode()
print('Private actual replay:',out)
