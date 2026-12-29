"""Authorized source-only replay into explicit new private directory."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: python replay.py EXT_SOURCE_DIR CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
for n,h in [('PC-source-private.npz','0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'),('PC-original-copy.glb','00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029'),('Mobile-source-private.npz','c7e7cef3e9870da698e98126a747bacb2987f9c4ea02aa6b95b610c2c9642cf1'),('Mobile-original-copy.glb','ce64af4973f646e6acf4e0f6ec6d52d2977208df048ea4b6b07c84b5d5748a71')]:assert sha(src/n)==h,n
out.mkdir(parents=True,exist_ok=False);[(out/d).mkdir()for d in ('results','truth-private','predictions-private')]
for n in ('protocol.md','protocol.sha256'):shutil.copy2(R/n,out/n)
for p in (R/'code').glob('*.py'):shutil.copy2(p,out/p.name)
env=dict(os.environ,ANIMAKE_E12_REPO=str(repo),ANIMAKE_E12_SOURCE_DIR=str(src))
for n in ('qualify.py','predict.py','evaluate.py','diagnose.py'):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
print('Actual private source qualification/prediction/held diagnostic outputs:',out)
