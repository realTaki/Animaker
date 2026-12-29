"""Source-only authorized private replay; source qualification stop remains part of actual code."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: python replay.py SOURCE_ZIP CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(src)=='6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8'
for line in (R/'deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
out.mkdir(parents=True,exist_ok=False);[(out/d).mkdir()for d in ('results','truth-private','candidate-private')]
for n in ('protocol.md','protocol.sha256'):shutil.copy2(R/n,out/n)
for p in (R/'code').glob('*.py'):shutil.copy2(p,out/p.name)
env=dict(os.environ,ANIMAKE_E10_REPO=str(repo),ANIMAKE_E10_SOURCE_ZIP=str(src))
for n in ('qualify.py','transfer.py','evaluate.py'):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
print('Actual authorized private outputs:',out)
