"""After verified Q3/e10 replay, reconstruct Q3/e11 in a fresh local directory. No provider calls."""
from pathlib import Path
import os,sys,argparse,json,hashlib,subprocess,shutil
H=Path(__file__).resolve().parent;lin=json.loads((H/'source-lineage.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--e10-replay',type=Path,required=True);p.add_argument('--e10-report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repo',type=Path,default=H.parents[2]);a=p.parse_args()
e10=a.e10_replay.resolve(strict=True);rep=a.e10_report.resolve(strict=True);assert sha(rep)==lin['e10_source_receipt_sha256'] and sha(e10/'fits/native/reconstruction.npy')==lin['e10_native_reconstruction_sha256'];assert sha(e10/'private_eval/truth_triangles.npy')==lin['source_truth_sha256']
out=a.out.resolve();assert not out.exists();out.mkdir(mode=0o700);f=out/'frozen';f.mkdir()
for name,expected in lin['frozen_files'].items():
 prefix='researches/Q3/e5' if name in ('compositional_hair.py','hjt_eval_kit.py') else 'base/qa'
 raw=subprocess.check_output(['git','show',f'f199d0b1283d1396f3940564b9e00be73cb74022:{prefix}/{name}'],cwd=a.repo)
 assert hashlib.sha256(raw).hexdigest()==expected;(f/name).write_bytes(raw)
for name in ('camera.json','prepare_visible.py','fit.py','evaluate.py'):shutil.copyfile(H/name,out/name)
env={**os.environ,'ANIMAKE_E10_REPLAY':str(e10),'ANIMAKE_E10_REPORT':str(rep),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
def run(*v):subprocess.run([sys.executable,*v],cwd=out,env=env,check=True)
run('prepare_visible.py');assert sha(out/'train-visible-packet.npz')==lin['source_visible_packet_sha256']
run('fit.py','--packet','train-visible-packet.npz','--camera','camera.json','--out','fits');run('evaluate.py')
ignore={'grouping_wall_sec','hull_wall_sec','shared_proxy_wall_sec'}
def normalized(x):
 if isinstance(x,dict):return {k:normalized(v) for k,v in x.items() if k not in ignore}
 if isinstance(x,list):return list(map(normalized,x))
 return x
assert normalized(json.loads((H/'result.json').read_text()))==normalized(json.loads((out/'actual-eval/result.json').read_text()))
v=json.loads((H/'independent-replay.json').read_text())
for k,want in v['exact_files'].items():assert sha(out/k)==want
print('PASS exact source visible labels, proxy/fit group meshes, mapped evaluation, comparison and metrics.')
