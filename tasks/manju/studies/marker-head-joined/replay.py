"""Verify or optionally replay the original role checkpoint, never overwrite its evidence."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys
D=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
for name in ('repo','source-study','c1','joined-old','historical-b'):
    p.add_argument('--'+name,required=True,type=Path)
p.add_argument('--run',action='store_true',help='Explicitly run the original bounded fit in a fresh directory. Default is check-only.')
p.add_argument('--out',type=Path)
a=p.parse_args()
repo,s=(a.repo.resolve(),a.source_study.resolve())
sha=lambda data:hashlib.sha256(data).hexdigest()
def need(path,digest):
    path=Path(path)
    assert path.is_file() and sha(path.read_bytes())==digest,f'exact external input unavailable: {path}'
    return path
def get(name):return json.loads((D/name).read_text())
M=get('pinned-sources.json'); E=get('actual-evaluation.json'); F=get('fit-result.json'); Q=get('independent-qa.json')
# Original exact source code and all preserved receipt/figure bytes with original QA identities.
for name,h in Q['source_and_freeze']['exact_files'].items():
    if (D/name).is_file(): need(D/name,h)
track=need(D/M['cameraTrack']['path'],M['cameraTrack']['sha256'])
video=need(repo/M['sourceVideo']['path'],M['sourceVideo']['sha256'])
fixed={k:need(v.resolve(),M['externalComparators'][key]) for k,v,key in (
    ('C1',a.c1,'C1'),('joined-old',a.joined_old,'joined-old'),('historical-B',a.historical_b,'historical-B-required-by-original-renderer'))}
def original(path,r):
    rev=r['commit']+':'+path
    blob=subprocess.check_output(['git','-C',str(repo),'rev-parse',rev],text=True).strip()
    assert blob==r['gitBlob'],f'historical Git blob differs: {path}'
    data=subprocess.check_output(['git','-C',str(repo),'show',rev])
    assert sha(data)==r['sha256'],f'historical source bytes differ: {path}'
    return data
pins={name:original(name,r)for name,r in M['pinnedSources'].items()}
helpers={Path(name).name:original(name,r)for name,r in M['legacyRendererSources'].items()}
cams=json.loads(helpers['cameras.json'])
for item in E['legacy_rows']:
    fr=item['frame']; c=cams['frames'][str(fr)]
    extra=fr in (45,115)
    folder=s/'native-face-template/complete-head' if extra else s/'source'
    rgb=folder/(('source' if extra else 'crop')+f'-f{fr:03}.png')
    mask=folder/f'whole-f{fr:03}.png'
    assert c['rgbCropSha256']==item['sourceRGBSHA'] and c['wholeMaskSha256']==item['sourceMaskSHA']
    need(rgb,c['rgbCropSha256']);need(mask,c['wholeMaskSha256'])
print('Exact source video, camera observations, 16 pinned helper blobs, four legacy renderer helpers, three comparator GLBs and sixteen legacy crop/mask files verified.')
if not a.run:
    raise SystemExit(0)
assert a.out is not None,'--run requires a fresh --out path'
O=a.out.resolve()
O.mkdir(parents=True,exist_ok=True)
assert not any(O.iterdir()),'replay output must be empty'
for name in ('preflight.py','fit-once.py','evaluate.py','throat-support.py','protocol.md','camera-track.npz'):
    shutil.copy2(D/name,O/name)
for name,data in pins.items():
    f=O/'pinned'/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(data)
L=O/'legacy';L.mkdir();(L/'local-semantic-followup').mkdir()
for name,data in helpers.items():(L/name).write_bytes(data)
(L/'local-semantic-followup/C1-cc1.glb').symlink_to(fixed['C1'])
J=O/'prior-joined';J.mkdir();(J/'actual-manju-joined.glb').symlink_to(fixed['joined-old'])
adaptations=[]
def adapt(name,edits):
    f=O/name; before=f.read_bytes();t=before.decode()
    for old,new in edits:
        assert t.count(old)==1,(name,old)
        t=t.replace(old,new,1)
    f.write_text(t)
    adaptations.append({'file':name,'originalSHA256':sha(before),'adaptedSHA256':sha(f.read_bytes()),'change':'only external machine path literals'})
q=lambda x:'Path('+repr(str(x))+')'
adapt('preflight.py', [
    ("Path('/home/ubuntu/animaker-migration62/consolidated-role-worktree')",q(repo)),
    ("Path('/tmp/animake-pr7-review62.olJzFi/actual-manju-camera.npz')",q(O/'camera-track.npz'))])
adapt('evaluate.py',[
    ("Path('/workspace/animake-manju-broad-carrier62')",q(L)),
    ("Path('/tmp/animake-pr14-13-review62.RApK3v')",q(J))])
adapt('throat-support.py',[
    ("Path('/tmp/animake-pr14-13-review62.RApK3v/actual-manju-joined.glb')",q(J/'actual-manju-joined.glb'))])
(O/'path-adaptations.json').write_text(json.dumps(adaptations,indent=2)+'\n')
env={**os.environ,'ANIMA_REPO':str(O/'pinned'),'MANJU_SOURCE_STUDY':str(s),'MANJU_B_GLB':str(fixed['historical-B']),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
def run(name):
    subprocess.run([sys.executable,str(O/name)],cwd=O,env=env,check=True)
run('preflight.py')
need(O/'acquisition.npz',F['acquisitionSHA'])
need(O/'preflight.json',F['preflightSHA'])
run('fit-once.py')
need(O/'marker-head-joined.glb',F['modelSHA256'])
need(O/'editable-controls.npz',F['editableControlsSHA256'])
run('evaluate.py')
actual=json.loads((O/'actual-evaluation.json').read_text())
for key in ('source_sha256','physical','marker_means','legacy_means','marker_rows','legacy_rows'):
    assert actual[key]==E[key],f'numeric replay differs: {key}'
run('throat-support.py')
need(O/'actual-throat-support.json',sha((D/'actual-throat-support.json').read_bytes()))
print('Exact model, editable control packet, actual numeric geometry and contour receipts reproduced. Compare local board JPEG readback separately.')
