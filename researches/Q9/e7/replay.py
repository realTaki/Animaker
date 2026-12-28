"""Portable launch adapter for the original preserved Q9/e7 scientific driver.
It only adapts machine-specific repository/source paths in a fresh code copy.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path

D=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--python',default=sys.executable)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--consumer',action='store_true')
a=p.parse_args()
repo,source,out=(getattr(a,k).resolve()for k in ('repo','source','out'))
sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
cfg=json.loads((D/'protocol.json').read_text())
runtime=json.loads((D/'runtime.json').read_text())
assert source.is_file() and sha(source)==cfg['source_sha256'],'exact source GLB unavailable'
for name,digest in runtime['nativeHelpers'].items():
 assert sha(repo/name)==digest,f'helper differs: {name}'
if out.exists() and any(out.iterdir()):
 raise ValueError('Use an empty/new replay directory, never the archived evidence')
out.mkdir(parents=True,exist_ok=True)
for k in ('common.py','prepare.py','bake.py','export.py','evaluate.py','viewer.mjs','capture.mjs','render.sh','view.html','board.py','protocol.json','prefit-coordinate-clarification.md'):
 shutil.copy2(D/k,out/k)
s=(out/'common.py').read_text()
old_r="R=Path('/home/ubuntu/animaker-migration62/consolidated-role-worktree')"
old_s="SOURCE=R/'dist/pilot/anime-pilot.glb';"
assert s.count(old_r)==s.count(old_s)==1
s=s.replace(old_r,'R=Path('+repr(str(repo))+')').replace(old_s,'SOURCE=Path('+repr(str(source))+');')
(out/'common.py').write_text(s)
(out/'portable-path-adapter.json').write_text(json.dumps({'originalCommonSHA':sha(D/'common.py'),'adaptedCommonSHA':sha(out/'common.py'),'onlyChanges':['repository locator','exact authorized source locator'],'sourceSHA':sha(source)},indent=2)+'\n')
env=dict(os.environ,MPLBACKEND='Agg')
def run(args):subprocess.run([str(x)for x in args],cwd=out,env=env,check=True)
for script in ('prepare.py','bake.py','export.py','evaluate.py'):
 run([a.python,script])
orig=json.loads((D/'candidate-freeze.json').read_text())
actual=json.loads((out/'candidate-freeze.json').read_text())
for k in 'ABC':
 assert orig['actualArms'][k]['sha256']==actual['actualArms'][k]['sha256'],f'candidate bytes differ ({k})'
orig=json.loads((D/'evaluation.json').read_text());act=json.loads((out/'evaluation.json').read_text())
for key in ('UV','actualMipEdgeFootprint','heldRows','aggregateCommonPxWeighted','commonCoverage','gates'):
 assert orig[key]==act[key],f'actual replay result differs ({key})'
print('Exact candidate GLBs and primary numeric receipts reproduced.')
if a.consumer:
 (out/'source-actual.glb').symlink_to(source)
 (out/'node_modules').symlink_to(repo/'node_modules',target_is_directory=True)
 run([repo/'node_modules/.bin/esbuild','viewer.mjs','--bundle','--format=esm','--outfile=viewer.bundle.mjs'])
 for arm in ('source','A','B','C'):
  run(['bash','render.sh',arm])
 run([a.python,'board.py'])
 print('Native renderer replay complete (compare local driver-specific PNG evidence separately).')
