"""Reproduce actual e15 matched models and score using independently rebuilt Q3/e10 and e11 source packets."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--e10-replay',type=Path,required=True);p.add_argument('--e11-replay',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();E10=a.e10_replay.resolve(strict=True);E11=a.e11_replay.resolve(strict=True);assert sha(E10/'private_eval/truth_triangles.npy')==l['source_truth_sha256']
for n,h in l['e11_inputs'].items():assert sha(E11/n)==h,(n,sha(E11/n),h)
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('fit.py','evaluate.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_E10_REPLAY':str(E10),'ANIMAKE_E11_REPLAY':str(E11),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
for n in ('fit.py','evaluate.py'):subprocess.run([sys.executable,n],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,h in l['e15_exact_artifacts'].items():assert sha(O/n)==h,(n,sha(O/n),h)
a=json.loads((H/'fit-receipt.json').read_text());b=json.loads((O/'fit/fit-receipt.json').read_text())
old=json.loads((H/'prior-visible-fit-receipt.json').read_text());new=json.loads((E11/'fits/visible/fit.json').read_text());assert a['old_fit_sha256']==sha(H/'prior-visible-fit-receipt.json') and b['old_fit_sha256']==sha(E11/'fits/visible/fit.json')
for k in ['grouping_wall_sec','hull_wall_sec']:old.pop(k);new.pop(k)
assert old==new
for k in ['recreate_A_and_support_wall_seconds','B_sheet_construction_wall_seconds','old_fit_sha256']:a.pop(k);b.pop(k)
assert a==b
a=json.loads((H/'result.json').read_text());b=json.loads((O/'actual-eval/result.json').read_text());assert b['fit_receipt_sha256']==sha(O/'fit/fit-receipt.json');a.pop('fit_receipt_sha256');b.pop('fit_receipt_sha256');assert a==b
print('PASS 11 candidate/rail/figure files byte-identical; model fit and complete all-case metric receipts equal excluding two wall times and derived linkage.')
