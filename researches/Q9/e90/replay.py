"""Optional exact authorized private source replay; preserve immutable original run and its failed preflight."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys,json
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve()for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=l.split();assert sha(repo/p)==h,p
assert sha(src/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
out.mkdir(parents=True,exist_ok=False);deps=R/'deps'
for n in ('protocol.md','acquisition-protocol.md'):shutil.copy2(R/n,out/n)
for p in (R/'code').glob('*.py'):
 s=p.read_text().replace('ANIMAKE_LOCAL_PATHS/e90/p001',str(repo)).replace('ANIMAKE_LOCAL_PATHS/e90/p005',str(src))
 if p.name=='model.py':
  s=s.replace('sys.path[:0]=[str(S)', 'sys.path[:0]=['+repr(str(deps)))
  ls=s.splitlines();i=next(i for i,v in enumerate(ls)if v.startswith('from donor_probe import'));ls.insert(i+1,'import donor_probe;donor_probe.D=S');s='\n'.join(ls)+'\n'
 (out/p.name).write_text(s)
# Original neutral initial failure and source masks are preserved; replay only revised readback, not original arbitrary 80V failure.
shutil.copy2(R/'receipts/qualify.log',out/'qualify.log');(out/'neutral-observations').mkdir()
for p in (R/'observations').glob('neutral-*.png'):shutil.copy2(p,out/'neutral-observations'/p.name)
paths=['model.py','qualify_neutral.py','qualify.log','neutral-observations/neutral-0.png','neutral-observations/neutral-90.png']
(out/'neutral-preflight.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in paths))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
run('neutral_readback.py')
a=json.loads((out/'neutral-qualification.json').read_text());b=json.loads((R/'receipts/neutral-qualification.json').read_text())
for d in (a,b):d.pop('originalNeutralPreflightSealSHA')
assert a==b
def make_lock(file,ls,qa):
 (out/file).write_text(''.join(f'{sha(out/p)}  {p}\n'for p in ls)+''.join(f'{sha(p)}  {p}\n'for p in [deps/'donor_probe.py',deps/'inspect_fbx.py',*[repo/p for p in qa]]))
make_lock('acquisition.sha256',['acquisition-protocol.md','model.py','qualify_neutral.py','neutral_readback.py','neutral-preflight.sha256','neutral-qualification.json','acquire.py','neutral-observations/neutral-0.png','neutral-observations/neutral-90.png'],['base/qa/render_views.py'])
run('acquire.py')
# Verify actual same source observations, not timing or relocated dependency lock hashes.
a=json.loads((out/'observations/acquisition.json').read_text());b=json.loads((R/'receipts/acquisition.json').read_text());assert a['actualSourceCases']==b['actualSourceCases']and a['actualQualifiedTargetCases']==b['actualQualifiedTargetCases']
x=json.loads((out/'truth-private/actual-original-target-field-hashes.json').read_text());y=json.loads((R/'receipts/actual-original-target-field-hashes.json').read_text());assert x['actualOriginalAuthorKeys']==y['actualOriginalAuthorKeys']
make_lock('protocol.sha256',['protocol.md','acquisition-protocol.md','acquisition.sha256','model.py','qualify_neutral.py','neutral_readback.py','acquire.py','fit.py','evaluate.py','neutral-preflight.sha256','neutral-qualification.json','neutral-observations/neutral-0.png','neutral-observations/neutral-90.png','observations/Neck_M-0.png','observations/Neck_M-90.png','observations/Neck_Slim-0.png','observations/Neck_Slim-90.png','observations/acquisition.json','truth-private/actual-original-target-field-hashes.json'],['base/qa/render_views.py','base/qa/strict_crossing_gate.py'])
run('fit.py');run('evaluate.py');print('Authorized exact source replay with newly localized locks/timing:',out)
