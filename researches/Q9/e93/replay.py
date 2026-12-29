"""Optional authorized private replay from original archived actual masks; no candidate was rerun to produce this reader."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys
H=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (H/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=l.split();assert sha(repo/p)==h,p
assert sha(src/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
out.mkdir(parents=True,exist_ok=False);deps=H/'deps'
for n in ('protocol.md','acquisition-protocol.md'):shutil.copy2(H/n,out/n)
for p in (H/'code').glob('*.py'):
 s=p.read_text().replace('ANIMAKE_LOCAL_PATHS/e93/p001',str(repo)).replace('ANIMAKE_LOCAL_PATHS/e93/p005',str(src))
 if p.name=='native_body.py':
  s=s.replace('sys.path[:0]=[str(S)', 'sys.path[:0]=['+repr(str(deps)))
  ls=s.splitlines();i=next(i for i,v in enumerate(ls)if v.startswith('from donor_probe import'));ls.insert(i+1,'import donor_probe;donor_probe.D=S');s='\n'.join(ls)+'\n'
 (out/p.name).write_text(s)
for p in ['neutral-qualification.json','neutral-seam-qualification.json']:
 shutil.copy2(H/'receipts'/p,out/p)
for sub,files in [('neutral-observations',['Hand-neutral-top.png']),('observations',['Hand_M-top.png','acquisition.json']),('truth-private',['actual-original-target-field-hash.json'])]:
 d=out/sub;d.mkdir()
 for f in files:shutil.copy2(H/('observations' if f.endswith('.png')else 'receipts')/f,d/f)
# Original acquisition and source-neutral receipts retained. Adapt dependency path locks only; original bytes preserved in archive.
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
def lock(file):
 lines=[]
 for ln in (H/'receipts'/file).read_text().splitlines():
  oldh,p=ln.split()
  if p.startswith('ANIMAKE_LOCAL_PATHS/e93/p006'):q=deps/Path(p).name
  elif p.startswith('ANIMAKE_LOCAL_PATHS/e93/p002'):q=repo/p.split('/consolidated-role-worktree/',1)[1]
  else:q=out/p
  h=sha(q)
  if p not in ('native_body.py','acquisition.sha256'):assert h==oldh,(p,h,oldh)
  lines.append(f'{h}  {q if p.startswith("/")else p}\n')
 (out/file).write_text(''.join(lines))
lock('acquisition.sha256');lock('protocol.sha256')
run('fit.py');run('evaluate.py')
print('Authorized exact-source replay using archived observed masks, localized dependency lock, new timing:',out)
