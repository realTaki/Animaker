"""Optional private actual native source replay; original source untouched, no network or canonical repo changes."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
assert sha(src/'private/Sick_v1.1.zip')=='6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8'
out.mkdir(parents=True,exist_ok=False);shutil.copy2(R/'protocol.md',out/'protocol.md')
for p in (R/'code').glob('*.py'):shutil.copy2(p,out/p.name)
env=dict(os.environ,ANIMAKE_Q4E11_SRC=str(src),ANIMAKE_Q4E11_REPO=str(repo),ANIMAKE_Q4E11_DEPS=str(R/'deps'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
run('qualify.py')
names=['protocol.md','qualify.py','source-qualification.json','alpha_model.py','known.py','freeze.py']
(out/'protocol.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in names))
for n in ('freeze.py','evaluate.py'):run(n)
print('Private actual authorized replay:',out)
