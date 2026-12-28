"""Replay the current Willow G30 role-local groom in a fresh external folder."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--head-mesh', type=Path, required=True)
    p.add_argument('--head-glb', type=Path, required=True)
    p.add_argument('--video', type=Path, default=ROOT / 'tasks/willow/inputs/turntables/willow-gemini-turntable-silent.mp4')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists() or out == HERE or HERE in out.parents:
        raise ValueError('Choose a new output folder outside the checked-in source study.')
    receipt = json.loads((HERE / 'inputs-receipt.json').read_text())
    for path, key in ((a.head_mesh, 'head_mesh_sha256'), (a.head_glb, 'head_glb_sha256'),
                      (a.video, 'source_video_sha256'), (ROOT / 'base/qa/strict_crossing_gate.py', 'strict_crossing_gate_sha256')):
        if sha(path.resolve()) != receipt[key]:
            raise ValueError('Historical input differs: ' + key)
    out.mkdir(parents=True)
    shutil.copytree(HERE / 'src', out / 'src')
    shutil.copyfile(HERE / 'inputs-receipt.json', out / 'inputs-receipt.json')
    (out / 'node_modules').symlink_to(ROOT / 'node_modules', target_is_directory=True)
    env = dict(os.environ, ANIMAKE_REPO_ROOT=str(ROOT), WILLOW_VIDEO=str(a.video.resolve()),
               WILLOW_HEAD_MESH=str(a.head_mesh.resolve()), WILLOW_HEAD_GLB=str(a.head_glb.resolve()),
               PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')

    def call(*argv):
        subprocess.run([str(x) for x in argv], cwd=out, env=env, check=True)

    def py(script, *args):
        call(sys.executable, 'src/' + script, *args)

    py('prepare_inputs.py')
    crops = {n: sha(out / 'observations' / n) for n in receipt['expected_source_crop_png_sha256']}
    if crops != receipt['expected_source_crop_png_sha256']:
        raise RuntimeError('Historical crop decoding differs; inspect new source registration separately.')
    py('build_groom.py')
    py('resolve_central_layer_depth.py')
    py('curve_source_terminal_tips.py')
    call('node', 'src/export.mjs', 'G30')
    py('audit_groom.py', 'G30')
    py('portable_hair_pigment.py', 'G30')
    names = {'expected_current_groom_G28_pre_sha256': 'groom-G28-pre.json',
             'expected_current_groom_G28_sha256': 'groom-G28.json',
             'expected_current_groom_G30_sha256': 'groom-G30.json',
             'expected_current_G30_geometry_glb_sha256': 'willow-segmented-G30.glb',
             'expected_current_G30_fixed_pigment_glb_sha256': 'willow-segmented-G30-fixed-pigment.glb'}
    actual = {key: sha(out / 'dist' / name) for key, name in names.items()}
    exact = {key: value == receipt[key] for key, value in actual.items()}
    summary = {'source_crops_exact': len(crops), 'actual_output_sha256': actual, 'matches_historical': exact}
    (out / 'replay-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'{len(crops)} exact registered crops; {sum(exact.values())}/{len(exact)} original groom artifacts exact.')
    if not all(exact.values()):
        raise RuntimeError('Historical groom replay differs; compare actual receipts.')

if __name__ == '__main__':
    main()
