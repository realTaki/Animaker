#!/usr/bin/env python3
"""Execute original Lumine side-lock/branch or open-cap studies on exact external actual source."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = {
    'Lumine-default-mesh.fbx': '4ff5fbe182b1c16824cf5f661973b6d204281eb5cef58ad83edc26baf069d254',
    'private-inspection-arrays.json': '8103c83e7568718654f90d6b1c560291a02bae462bbb0fc558c679470933ccb0',
    'private-inspection-with-normals.json': '6f581a11e189239ff68a89d7f05bc49cb6e0e4dfb4424441574de4494e9f398b',
}
GEOMETRY = 'e3e750f228bedfb8e1bbde460fa3cd13a10ab8801cfc215329dacab875b784e6'
TRUTH_RECEIPT = '037b540bcbb3134ddb1f878152c146bec6ac0e91b221dcd0adc93f2c514db684'
API = {'mask_row_inverse.py':'cba2b858e117576edc5ae7e236496f98744f95936eea77e8c0464a3d6741ecca', 'mask_section_topology.py':'9e7bd59c8d63987edd3e908be49a8af5cf3dc219ef1d720a12ede63488988453'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p, digest):
    if not p.is_file() or sha(p) != digest:
        raise ValueError(f'Source identity mismatch or missing input: {p.name}')
def execute(cwd, env, *cmd):
    print('+', *[Path(c).name if isinstance(c,Path) else c for c in cmd], flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=True)
def script(d, env, name): execute(d,env,sys.executable,d/name)
def seal(d, value, lock):
    p=d/value
    (d/lock).write_text(f'{sha(p)}  {value}\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=['side-locks','cap','all'],default='all')
    p.add_argument('--workdir',type=Path)
    p.add_argument('--fbx',type=Path,help='Exact privately acquired Lumine Default native FBX; or supply existing --extracted.')
    p.add_argument('--blender',default='blender')
    p.add_argument('--extracted',type=Path,help='External original extracted source directory, exact prepared array and FBX identities.')
    p.add_argument('--truth',type=Path,help='Optional external original calibrated truth directory, exact receipt/geometry identities; otherwise render using original preparation.')
    p.add_argument('--prepare-only',action='store_true',help='Reproduce actual source observations, without candidate fitting or held scoring.')
    p.add_argument('--stored-results',action='store_true')
    a=p.parse_args()
    if a.stored_results:
        paths=[]
        if a.study in ('side-locks','all'):paths.extend((HERE.parent/'e1/receipts/lumine-side-locks').glob('*.json'))
        if a.study in ('cap','all'):paths.extend((HERE.parent/'e2/receipts').glob('*.json'))
        print(json.dumps({x.name:json.loads(x.read_text()) for x in sorted(paths)},indent=2));return
    if not a.workdir or not (a.fbx or a.extracted):p.error('Supply --workdir plus --fbx or --extracted')
    work=a.workdir.resolve()
    if work.exists() or work==ROOT or ROOT in work.parents: p.error('Choose a new external work directory')
    for name,digest in API.items():verify(ROOT/'base/fit'/name,digest)
    for rel,item in json.loads((HERE/'source-lineage.json').read_text()).items():
        verify(ROOT/item['repoRelativePath'],item['portableSHA256'])
    # Existing external source can be reused instead of a fresh extraction.
    work.mkdir(mode=0o700)
    shutil.copytree(HERE/'code',work,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    extracted=work/'private-hjt-lumine-study';truth=work/'hjt-lumine-head-truth-v1';side=work/'hjt-side-lock-fit-v1'
    env=os.environ.copy();env.update(ANIMAKER_LUMINE_EXTRACTED=str(extracted),ANIMAKER_LUMINE_TRUTH=str(truth),PYTHONPATH=str(ROOT)+os.pathsep+env.get('PYTHONPATH',''),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if a.extracted:
        for name,digest in SOURCE.items():
            src=a.extracted.resolve()/name;verify(src,digest);(extracted/name).symlink_to(src)
    else:
        src=a.fbx.resolve();verify(src,SOURCE['Lumine-default-mesh.fbx']);(extracted/'Lumine-default-mesh.fbx').symlink_to(src)
        for name in ['read-fbx.py','read-normals.py']:execute(extracted,env,a.blender,'-b','-t','2','--python-exit-code','1','--python',extracted/name)
    for name,digest in SOURCE.items():verify(extracted/name,digest)
    if a.truth:
        t=a.truth.resolve();verify(t/'camera-and-source-receipt.json',TRUTH_RECEIPT);verify(t/'private-head-subset-source-PI.npz',GEOMETRY)
        for name in ['camera-and-source-receipt.json','private-head-subset-source-PI.npz','fit_horizontal','fit_mixed']:(truth/name).symlink_to(t/name)
    else:script(truth,env,'render_hjt_head.py')
    verify(truth/'private-head-subset-source-PI.npz',GEOMETRY)
    receipt=json.loads((truth/'camera-and-source-receipt.json').read_text());assert receipt['source_sha256']==SOURCE['Lumine-default-mesh.fbx'] and receipt['private_source_geometry']['sha256']==GEOMETRY
    if a.study in ('side-locks','all'):
        script(side,env,'prepare.py')
        if not a.prepare_only:
            script(side,env,'fit_masks_only.py');seal(side,'frozen-mask-only-controls.json','BEFORE_HELD_CONTROL_SHA256');script(side,env,'held_eval.py')
            row=side/'row-refinement';script(row,env,'fit_row.py');seal(row,'frozen-row-controls.json','BEFORE_NEW_HELD_SHA256');script(row,env,'new_held_prepare.py');script(row,env,'eval_new.py')
            fork=side/'fork-fit-v1';script(fork,env,'fit.py');script(fork,env,'eval.py')
    if a.study in ('cap','all'):
        script(truth,env,'isolated_cap_fringe_private.py')
        if not a.prepare_only:
            cap=truth/'cap-inverse-disk-v1';script(cap,env,'fit.py');script(cap,env,'eval.py');script(cap,env,'cap_observability.py')
    if a.study=='all' and not a.prepare_only:execute(work,env,sys.executable,work/'present_q3_actual.py','--study-root',work)
    print('Actual external pipeline complete:',a.study,'preparation only' if a.prepare_only else 'fit and evaluation')
if __name__=='__main__':main()
