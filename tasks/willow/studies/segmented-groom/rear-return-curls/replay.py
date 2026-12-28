"""Replay local rear-return curls on the exact G30 controls, in a new external run."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[4]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def need(p, expected):
    if not p.is_file() or sha(p) != expected:
        raise ValueError(f'Original evidence differs: {p.name}')
    return p

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--g30-run', type=Path, required=True)
    p.add_argument('--current-head-glb', type=Path, required=True)
    p.add_argument('--current-head-mesh', type=Path, required=True)
    p.add_argument('--previous-head-mesh', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    g30, head, mesh, previous = (x.resolve() for x in (a.g30_run, a.current_head_glb, a.current_head_mesh, a.previous_head_mesh))
    receipt = json.loads((PARENT/'inputs-receipt.json').read_text())
    need(ROOT/'base/qa/strict_crossing_gate.py', receipt['strict_crossing_gate_sha256'])
    need(head,'00f8b9b026306a58c9213d785501ead85c908a7e5132d33970f71772aac71ed1')
    need(mesh,'494563b175d79a0853d319051c12e5a99003b37e76812234037e4ebe54bcddbf')
    need(previous,receipt['head_mesh_sha256'])
    required={'groom-G30.json':'dcce2fe08a6ff872350860a24c8b49ac77eaf3c1e6226d4a266a3173f1067d44',
              'groom-G30-authoring.json':'84df9fa1d38f1914bc5ef9d7bb8e90332387a4428ee941ae81f3fd95b9012fbd',
              'willow-segmented-G30-fixed-pigment.glb':'13e4c690539f2aff175d6977f928186a122f4f83034470347707093a96cb143c'}
    for name,digest in required.items():
        need(g30/'dist'/name,digest)
    for name,digest in receipt['expected_source_crop_png_sha256'].items():
        need(g30/'observations'/name,digest)
    print('Original G30, twelve source crops, both head arrays/GLB and strict gate verified.')
    if a.check_only: return
    if a.out is None: p.error('--out is required for replay')
    out=a.out.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        raise ValueError('Choose a new external output directory.')
    out.mkdir(parents=True)
    (out/'dist').mkdir()
    shutil.copytree(PARENT/'src',out/'src')
    for s in (HERE/'src').iterdir():
        shutil.copyfile(s,out/'src'/s.name)
    (out/'observations').symlink_to(g30/'observations',target_is_directory=True)
    (out/'node_modules').symlink_to(ROOT/'node_modules',target_is_directory=True)
    for name in required:
        (out/'dist'/name).symlink_to(g30/'dist'/name)
    env=dict(os.environ,ANIMAKE_REPO_ROOT=str(ROOT),WILLOW_HEAD_MESH=str(previous),
             WILLOW_CURRENT_HEAD_MESH=str(mesh),WILLOW_CURRENT_HEAD_GLB=str(head),
             PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    def run(*cmd): subprocess.run(cmd,cwd=out,env=env,check=True)
    def py(script,*args): run(sys.executable,'src/'+script,*args)
    for script in ['refit_observed_rear_curl_pairs_G39.py','resolve_rear_curl_diagonals_G40.py','restore_observed_inner_curl_G41.py','resolve_final_curl_diagonals_G42.py']:
        py(script)
    need(out/'dist/groom-G42.json','435bfd02ec74e342db8d3ebb242e61aed1f3566cdc074ee3ec5162e8bd7271d7')
    need(out/'dist/groom-G42-authoring.json','bb288519b24576168f1a7bd885c7cbdaab06dd470f6c335c6b3a6e6b18378c4e')
    for arm in ['G40','G42']:
        run('node','src/export.mjs',arm);py('portable_hair_pigment.py',arm)
    need(out/'dist/willow-segmented-G42.glb','5de3cca9467de26c35c1292fc0091c9bbb1bb91b3ac81278c5b84039b9c608e0')
    need(out/'dist/willow-segmented-G42-fixed-pigment.glb','fd2dfacac69e3cb29b8532e091996c7400c115a7d0a42eeb9a94af9a9c1eb646')
    py('audit_groom.py','G42');py('audit_actual_current_curl_pair.py');py('visible_crossing_audit_current_head.py','G42')
    print('Geometry/pigment hashes verified. Use historical ordinary captures or optional capture wrapper for source image diagnostics.')

if __name__=='__main__': main()
