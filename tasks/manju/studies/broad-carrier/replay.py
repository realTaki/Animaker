"""One actual source-role candidate replay, independently frozen source and
pre-existing B comparator. Writes into new external output, no role update."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
P=argparse.ArgumentParser();P.add_argument('--repo',required=True,type=Path);P.add_argument('--source-study',required=True,type=Path);P.add_argument('--historical-b',required=True,type=Path);P.add_argument('--out',type=Path);P.add_argument('--check-only',action='store_true');a=P.parse_args()
D=Path(__file__).resolve().parent;repo=a.repo.resolve();s=a.source_study.resolve();b=a.historical_b.resolve()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(p,h):assert p.is_file() and sha(p)==h,(p,h)
need(repo/'base/qa/strict_crossing_gate.py','21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8')
need(repo/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4','3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6')
need(b,'5d2194ba3e235759cd160bf95c5d1cf03f1a4d6d9d6746198646db43b24b4610')
need(D/'cameras.json','23438606d2fd1187ddcbf34fbfe6bd8494831c5384c9d5baece0cd000f4191ef')
need(D/'controls.json','898bf84d4497fcc3a0ff18406e98a27e6c5d29cdf8733d45934d92ca48b8ffda')
need(D/'protocol.md','80acd6c0496d8097f713d7488ff38e72bc26e2a28e387363d051848233ec5a40')
for f in [0,45,86,115,138,176,76,210]:
 c=json.loads((D/'cameras.json').read_text())['frames'][str(f)];extra=f in [45,115];p=s/'native-face-template/complete-head' if extra else s/'source';need(p/(('source' if extra else 'crop')+f'-f{f:03}.png'),c['rgbCropSha256']);need(p/f'whole-f{f:03}.png',c['wholeMaskSha256'])
print('All pre-existing actual input / frozen source / dependency hashes exact.')
if a.check_only:raise SystemExit(0)
assert a.out is not None
O=a.out.resolve();O.mkdir(parents=True,exist_ok=True);assert not any(O.iterdir())
for n in ['controls.json','cameras.json','protocol.md','source-observe.py','build-carrier.py','direct-physical.py','render-actual.py']:shutil.copy2(D/n,O/n)
env={**os.environ,'ANIMA_REPO':str(repo),'MANJU_SOURCE_STUDY':str(s),'MANJU_B_GLB':str(b),'OPENBLAS_NUM_THREADS':'1'}
def run(f):subprocess.run([sys.executable,str(O/f)],cwd=O,env=env,check=True)
run('source-observe.py');need(O/'source-observations.json','71a1290d0be1e6ebe310558b78168a5dc989f804d9696a568e60bbdabf042271')
run('build-carrier.py')
need(O/'native-low.glb','8202b575e233c8b562f63ce40a024eca44fd2409e38d30a967f7e755bbd65a3a');need(O/'native-cc1.glb','b6f907e08b9c625a92113a3265d617ddd592b960af26f49f81b9c37d75c24e9f');need(O/'low-cage.json','718114aa0c3ece8a0dbadb951df4db0bc97a810c8ab5c0e1368b9171d6315eb1')
run('direct-physical.py');need(O/'physical-receipt.json','324f4b0df7447ffb648193bf300c564dc78c7676e6ce1871c77d553a1f5807b1')
run('render-actual.py');print('Actual numeric and figure receipts generated; JPEG/font implementation can differ across hosts.')
