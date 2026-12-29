"""Replay only with explicitly authorized original files; all generated outputs private."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: python replay.py SOURCE_DIR CANONICAL_BASE_QA_DIR NEW_PRIVATE_OUT')
src,qa,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for line in (R/'deps.sha256').read_text().splitlines():
    h,p=line.split();assert sha(qa/Path(p).name)==h,p
for n,h in [('Akari-Kira.vrm','a1e886307bcaa2753e0e2377eb06c7eeedf47a01a2d4198b25a098695e69c27c'),('Kimi.vrm','27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb')]:assert sha(src/n)==h,n
out.mkdir(parents=True,exist_ok=False);[(out/d).mkdir()for d in ('results','truth-private','candidate-private')]
for n in ('protocol.md','protocol.sha256'):shutil.copy2(R/n,out/n)
for p in (R/'code').glob('*.py'):shutil.copy2(p,out/p.name)
env=dict(os.environ,ANIMAKE_Q4E9_QA_DIR=str(qa),ANIMAKE_Q4E9_SOURCE_DIR=str(src))
for name in ('qualify-neutral.py','transfer.py','evaluate.py'):subprocess.run([sys.executable,str(out/name)],cwd=out,env=env,check=True)
print('Actual private outputs:',out)
