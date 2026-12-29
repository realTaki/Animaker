"""Optional authorized private source replay; actual original role GLB and source archive required."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys,json
R=Path(__file__).resolve().parent
if len(sys.argv)!=4:raise SystemExit('Usage: replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT')
src,repo,out=[Path(x).resolve() for x in sys.argv[1:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (R/'receipts/qa-deps.sha256').read_text().splitlines():
 h,p=line.split();assert sha(repo/p)==h,p
assert sha(src/'private/Sick_v1.1.zip')=='6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8'
assert sha(repo/'dist/willow/willow-wardrobe.glb')=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
out.mkdir(parents=True,exist_ok=False);shutil.copy2(R/'protocol.md',out/'protocol.md');deps=out/'deps';deps.mkdir()
for k in ('donor_probe.py','inspect_fbx.py'):shutil.copy2(R/'deps'/k,deps/k)
for p in (R/'code').glob('*.py'):
 s=p.read_text().replace('ANIMAKE_LOCAL_PATHS/e87/p001',str(repo))
 (out/p.name).write_text(s)
p=R/'deps/native_author_payload_source.py';s=p.read_text().replace('ANIMAKE_LOCAL_PATHS/e87/p001',str(repo)).replace('ANIMAKE_LOCAL_PATHS/e87/p007',str(src))
s=s.replace('sys.path[:0]=[str(S)', 'sys.path[:0]=['+repr(str(deps)))
ls=s.splitlines();i=next(i for i,v in enumerate(ls)if v.startswith('from donor_probe import'));ls.insert(i+1,'import donor_probe;donor_probe.D=S');(deps/p.name).write_text('\n'.join(ls)+'\n')
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def run(n):subprocess.run([sys.executable,str(out/n)],cwd=out,env=env,check=True)
# Same exact fixed source geometry/labels, original qualification timing is historical, not reproducible as identical elapsed time.
run('qualify.py')
a=json.loads((out/'source-qualification.json').read_text());b=json.loads((R/'receipts/source-qualification.json').read_text())
for v in (a,b):
 v.pop('elapsedS')
 for z in v['actualSourceCases'].values():
  for q in z['actualCanonicalSourceWitnesses'].values():q.pop('canonicalSeconds')
assert a==b
shutil.copy2(R/'receipts/source-snapshot.sha256',out/'source-snapshot.sha256')
subprocess.run(['sha256sum','-c','source-snapshot.sha256'],cwd=out,check=True)
names=['protocol.md','source.py','qualify.py','incremental.py','compare.py','source-qualification.json','source-snapshot.sha256','deps/native_author_payload_source.py']
(out/'protocol.sha256').write_text(''.join(f'{sha(out/p)}  {p}\n'for p in names)+''.join(f'{sha(p)}  {p}\n'for p in [deps/'donor_probe.py',deps/'inspect_fbx.py',*[repo/n for n in ('base/qa/posed_glb.py','base/qa/topology_gate.py','base/qa/radius_bucket_contacts.py','base/qa/strict_crossing_gate.py','base/qa/render_views.py')]]))
run('compare.py')
print('Authorized actual source replay, timing naturally varies:',out)
