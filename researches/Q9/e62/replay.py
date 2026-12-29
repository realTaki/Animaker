"""Optional private actual source replay only, no native source changes."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_AKANE_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
assert sha(src/'private/akane_ver1.0.zip')=='eedd44f313915ebec25be135aa33c0844433b257324f0f07999a202914560518'
out.mkdir(parents=True,exist_ok=False);shutil.copy2(R/'protocol.md',out/'protocol.md')
for p in (R/'code').glob('*.py'):shutil.copy2(p,out/p.name)
env=dict(os.environ,ANIMAKE_Q9E62_SRC=str(src),ANIMAKE_Q9E62_REPO=str(repo),ANIMAKE_Q9E62_DEPS=str(R/'deps'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
run('qualify.py');run('source_host_board.py')
names=['protocol.md','qualify.py','source-qualification.json','neutral-anchor-recipe-private.json','source_host_board.py','source-host-visual-qualification.json','source_model.py','freeze.py']
(out/'protocol.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in names))
for n in ('freeze.py','evaluate.py'):run(n)
print('Private authorized actual source replay:',out)
