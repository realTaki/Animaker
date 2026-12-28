"""Replay original actual Q2/e13 source using existing source-owned prior role outputs.
No raw assets are copied into the research tree. --check-only validates hashes
and required dependency paths without writing outputs."""
from pathlib import Path
import argparse,hashlib,os,subprocess,sys,shutil
P=argparse.ArgumentParser();P.add_argument('--repo',type=Path,required=True);P.add_argument('--prior-r3',type=Path,required=True);P.add_argument('--historical-a',type=Path,required=True);P.add_argument('--reference-study',type=Path,required=True);P.add_argument('--out',type=Path);P.add_argument('--check-only',action='store_true');P.add_argument('--render',action='store_true');args=P.parse_args()
S=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(path,digest):
 assert path.is_file(),path
 assert sha(path)==digest,(path,sha(path),digest)
 return path
repo=args.repo.resolve();r3=args.prior_r3.resolve();old=args.historical_a.resolve();src=args.reference_study.resolve()
need(r3/'native-complete-head.glb','8b5215bf51d5339b953f0c3cfb18967c289df828c81cb9e21ef8aa1dae9835fe')
need(r3/'complete.npz','519d86c74f74f4560f26ef82a3989b44098956062b4ac56fed8ded8dddc4a15c')
need(old,'bb2fb4fe3984f2419f7bbef62568c39b30a0d54bcc6c86a0d5d8a37462eb4de2')
need(repo/'tasks/willow/studies/semantic-face-patch/planar_surface_cut.py','a01db9384fccc52a8db23e40d8b1b50587bf7095f1ba55006697987da4d7dbb6')
need(repo/'base/qa/strict_crossing_gate.py','21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8')
need(repo/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4','3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6')
import json
actual=json.loads((S/'actual-visual-receipt.json').read_text())
for row in actual['frames']:
 f=row['frame'];base=src/'native-face-template/complete-head' if f in (45,115) else src/'source'
 name='source' if f in (45,115) else 'crop'
 need(base/f'{name}-f{f:03}.png',row['sourceRGBsha256']);need(base/f'whole-f{f:03}.png',row['sourceMaskSHA256'])
print('All pre-existing actual source and dependency hashes verified.')
if args.check_only:raise SystemExit(0)
assert args.out is not None
D=args.out.resolve()
D.mkdir(parents=True,exist_ok=True);assert not any(D.iterdir()),D
for f in ['anatomy.py','pack.py','a-plus.py','glb_io.py','quick-audit.py','actual-audit.py','edit-audit.py','cameras.json','view.mjs','view.html','capture.mjs','render.sh','make-board.py']:shutil.copy2(S/f,D/f)
env={**os.environ,'E13_REPO':str(repo),'E13_R3':str(r3),'E13_A_GLB':str(old),'E13_BASE_STUDY':str(src),'OPENBLAS_NUM_THREADS':'1'}
def run(*a):subprocess.run(a,cwd=D,env=env,check=True)
for f in ['anatomy.py','quick-audit.py','pack.py','a-plus.py']:run(sys.executable,f)
need(D/'B-modular-bare.glb','5d2194ba3e235759cd160bf95c5d1cf03f1a4d6d9d6746198646db43b24b4610')
need(D/'Aplus.glb','a4bf2adc0c1a60b170662bfded18253154a91bb38e3fbf0a91707e722af303ba')
for arm in ['A','B']:run(sys.executable,'actual-audit.py',arm)
need(D/'B-decoded-physical.json','08885364881eedb8e7a9f363e76d6390c395217d384afe70aa1bc4b38b450f69')
need(D/'Aplus-decoded-physical.json','7f789f9be693815d85c50f9d682283f192b8548510ed51d30c337750c9390e0c')
run(sys.executable,'edit-audit.py')
need(D/'B-ear-edit-audit.json','f14899b9dda0b1087be0bac8596a57f879d6511bffdc138bc09766881e45c886')
if args.render:
 (D/'node_modules').symlink_to(repo/'node_modules',target_is_directory=True)
 run(str(repo/'node_modules/.bin/esbuild'),'view.mjs','--bundle','--format=esm','--outfile=view.bundle.mjs')
 for mode in ['static','motion','parts']:run('bash','render.sh',mode)
 run(sys.executable,'make-board.py')
 print('Renderer images are GPU/renderer-dependent; compare actual captured image and receipt, not byte equality across machines.')
