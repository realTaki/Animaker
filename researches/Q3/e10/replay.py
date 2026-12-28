"""Reproduce the two fixed actual CPU arms using the exact user-obtained CC0 specimen; no ImageGen/API invocation."""
from pathlib import Path
import sys,argparse,hashlib,json,subprocess,os,shutil
P=Path(__file__).resolve().parent;lin=json.loads((P/'source-lineage.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--source-vrm',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repo',type=Path,default=P.parents[2]);a=p.parse_args()
src=a.source_vrm.resolve(strict=True);assert sha(src)=='3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2';out=a.out.resolve();assert not out.exists();out.mkdir(mode=0o700);f=out/'frozen';f.mkdir()
for name,digest in lin['frozen_files'].items():
 dir='researches/Q3/e5' if name in ('compositional_hair.py','hjt_eval_kit.py') else 'base/qa'
 raw=subprocess.check_output(['git','show',f"{lin['canonical_source_commit']}:{dir}/{name}"],cwd=a.repo);assert hashlib.sha256(raw).hexdigest()==digest;(f/name).write_bytes(raw)
for name in ('prepare.py','extract.py','fit_arm.py','evaluate.py','imagegen-train-sheet.png'):
 shutil.copyfile(P/name,out/name)
env={**os.environ,'ANIMAKE_GIRLA_VRM':str(src),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
def run(*v):subprocess.run([sys.executable,*v],cwd=out,env=env,check=True)
run('prepare.py');assert sha(out/'native-train-sheet.png')==lin['source_images_sha256']['native-train-sheet.png'];assert sha(out/'imagegen-train-sheet.png')==lin['source_images_sha256']['imagegen-train-sheet.png'];assert sha(out/'config.json')==sha(P/'config.json')
run('extract.py','--native','native-train-sheet.png','--generated','imagegen-train-sheet.png','--out','paired-extraction')
(out/'fits').mkdir()
for arm in ('native','generated'):run('fit_arm.py','--packet',f'paired-extraction/{arm}.npz','--config','config.json','--out',f'fits/{arm}')
run('evaluate.py','--extraction','paired-extraction','--fits','fits','--out','evaluation')
ignore={'runtime_sec','isolated_solver_wall_seconds'}
def normal(o):
 if isinstance(o,dict):return {k:normal(v) for k,v in o.items() if k not in ignore}
 if isinstance(o,list):return list(map(normal,o))
 return o
assert normal(json.loads((P/'result.json').read_text()))==normal(json.loads((out/'evaluation/result.json').read_text()))
assert (P/'actual-comparison.jpg').read_bytes()==(out/'evaluation/actual-comparison.jpg').read_bytes()
proof=json.loads((P/'independent-replay.json').read_text())
for arm in ('native','generated'):
 for name,want in proof['arms'][arm].items():assert sha(out/'fits'/arm/name)==want
print('PASS exact specimen/native image, both editable model outputs, complete normalized metrics and actual comparison.')
