"""Replay one existing same-cage C1 checkpoint into a fresh child of exact C0
run. Preserves authoritative original C0 inputs/generated assets."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
P=argparse.ArgumentParser();P.add_argument('--repo',required=True,type=Path);P.add_argument('--prior-run',required=True,type=Path);P.add_argument('--source-study',required=True,type=Path);P.add_argument('--historical-b',required=True,type=Path);P.add_argument('--check-only',action='store_true');a=P.parse_args()
D=Path(__file__).resolve().parent;repo=a.repo.resolve();r=a.prior_run.resolve();s=a.source_study.resolve();b=a.historical_b.resolve()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(p,h):assert p.is_file()and sha(p)==h,(p,h)
check(repo/'base/qa/strict_crossing_gate.py','21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8')
check(repo/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4','3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6')
check(b,'5d2194ba3e235759cd160bf95c5d1cf03f1a4d6d9d6746198646db43b24b4610')
for n,h in [('native-low.glb','8202b575e233c8b562f63ce40a024eca44fd2409e38d30a967f7e755bbd65a3a'),('native-cc1.glb','b6f907e08b9c625a92113a3265d617ddd592b960af26f49f81b9c37d75c24e9f'),('low-cage.json','718114aa0c3ece8a0dbadb951df4db0bc97a810c8ab5c0e1368b9171d6315eb1'),('cameras.json','23438606d2fd1187ddcbf34fbfe6bd8494831c5384c9d5baece0cd000f4191ef'),('render-actual.py','d38ea00b2b5666878a28c5444dfe61526593cef1e10f4cb5a9b81294870950e1'),('source-observe.py','274caabdfe33e070c6efe729686203dd6089b3470a1f8b5200ae1509d2ef1080')]:check(r/n,h)
check(D/'protocol.md','a5354045cb8fdcf1538e5faebfc472b6f47f143ddfe43fe44fcdd10c63a38c04')
check(D/'controls.json','809a8dc88d412899a93e7b8bac731c33f6363393a85d1f45198505c1d074d33e')
C=json.loads((r/'cameras.json').read_text())['frames']
for f in [0,138,86,176]:
 c=C[str(f)];kind='whole' if f in [0,138]else 'skin';check(s/'source'/f'{kind}-f{f:03}.png',c[f'{kind}MaskSha256'])
print('Exact original role/actual fit source preflight passed. Non-fit masks checked by renderer only after candidate freeze.')
if a.check_only:raise SystemExit(0)
o=r/'local-semantic-followup';o.mkdir()
for f in ['protocol.md','controls.json','fit-local.py','check-local.py','render-local.py']:shutil.copy2(D/f,o/f)
env={**os.environ,'ANIMA_REPO':str(repo),'MANJU_C0_DIR':str(r),'MANJU_SOURCE_STUDY':str(s),'MANJU_B_GLB':str(b),'OPENBLAS_NUM_THREADS':'1'}
def run(f):subprocess.run([sys.executable,str(o/f)],cwd=o,env=env,check=True)
run('fit-local.py')
check(o/'C1-low.glb','86493313fd631413cf924e78f8a9c1eb34d8665563659766e228748e27ac885f')
check(o/'C1-cc1.glb','e3c8ae7f95babb8a7f80c65f81a76404fee3852cbd52410f57af17da8fd188ad')
run('check-local.py');run('render-local.py')
old=json.loads((D/'actual-mask-receipt.json').read_text())
new=json.loads((o/'actual-mask-receipt.json').read_text())
for name in ['primaryComparison','sameVideoRegression']:
 assert old[name]==new[name],name
print('Exact new GLBs + all original eight shape scores and 24 raw PNGs verified.')
