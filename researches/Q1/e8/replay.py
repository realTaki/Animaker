"""Replay original diagnostic into a new private output with already authorized native source."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: python replay.py SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
out.mkdir(parents=True,exist_ok=False)
for d in ('observations','truth-private','results'):(out/d).mkdir()
shutil.copy2(R/'protocol.md',out/'protocol.md')
for p in (R/'code').glob('*.py'):shutil.copy2(p,out/p.name)
env=dict(os.environ,ANIMAKE_Q1E8_SRC=str(src),ANIMAKE_Q1E8_REPO=str(repo),ANIMAKE_Q1E8_DEPS=str(R/'deps'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for n in ('neutral-qualify.py','acquire.py','fit.py','evaluate.py'):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
print('Actual authorized private replay results:',out)
