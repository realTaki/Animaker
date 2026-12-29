"""Optional authorized private replay from archived original actual source masks."""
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
 if p.name=='source-only-scout.py':continue
 s=p.read_text().replace('ANIMAKE_LOCAL_PATHS/e96/p001',str(repo)).replace('ANIMAKE_LOCAL_PATHS/e96/p006',str(src))
 if p.name=='native_body.py':
  s=s.replace('sys.path[:0]=[str(S)', 'sys.path[:0]=['+repr(str(deps)))
  ls=s.splitlines();i=next(i for i,v in enumerate(ls)if v.startswith('from donor_probe import'));ls.insert(i+1,'import donor_probe;donor_probe.D=S');s='\n'.join(ls)+'\n'
 (out/p.name).write_text(s)
shutil.copy2(H/'receipts/neutral-qualification.json',out/'neutral-qualification.json')
for sub,files in [('neutral-observations',['neutral-top.png','neutral-profile.png']),('observations',['Foot_Slim-top.png','Foot_Slim-profile.png','acquisition.json']),('truth-private',['actual-author-field-hash.json'])]:
 d=out/sub;d.mkdir()
 for f in files:shutil.copy2(H/('observations'if f.endswith('.png')else'receipts')/f,d/f)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
def lock(file):
 lines=[]
 for ln in (H/'receipts'/file).read_text().splitlines():
  oldh,p=ln.split()
  if p.startswith('ANIMAKE_LOCAL_PATHS/e96/p007'):q=deps/Path(p).name
  elif p.startswith('ANIMAKE_LOCAL_PATHS/e96/p002'):q=repo/p.split('/consolidated-role-worktree/',1)[1]
  else:q=out/p
  h=sha(q)
  if p not in ('native_body.py','acquisition.sha256'):assert h==oldh,(p,h,oldh)
  lines.append(f'{h}  {q if p.startswith("/")else p}\n')
 (out/file).write_text(''.join(lines))
lock('acquisition.sha256');lock('protocol.sha256')
run('fit.py');run('evaluate.py')
print('Authorized original-source replay using archived observations and localized locks, new timings',out)
