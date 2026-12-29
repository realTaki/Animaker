"""Exact native-source replay without model call; compare actual train observations, geometry and all-case metrics."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil,ast
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
def fnsha(p,n):
 s=p.read_text();q=next(q for q in ast.parse(s).body if isinstance(q,ast.FunctionDef)and q.name==n);return hashlib.sha256(ast.get_source_segment(s,q).encode()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--e13-replay',type=Path,required=True);p.add_argument('--e11-replay',type=Path,required=True);p.add_argument('--e15-report',type=Path,required=True);p.add_argument('--girl-vrm',type=Path,required=True);p.add_argument('--akane-patch',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();E13=a.e13_replay.resolve(strict=True);E11=a.e11_replay.resolve(strict=True);E15=a.e15_report.resolve(strict=True);assert sha(E13/'result.json')==l['e13_source_result_sha256'];assert sha(E11/'fit.py')==l['e11_original_fit_source_sha256'];assert fnsha(E11/'fit.py','farthest')==l['e11_farthest_function_source_sha256'];assert fnsha(E15/'fit.py','sections')==l['e15_sections_function_source_sha256']
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('prepare.py','fit.py','evaluate.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_E13_REPLAY':str(E13),'ANIMAKE_E11_REPLAY':str(E11),'ANIMAKE_E15_REPORT':str(E15),'ANIMAKE_GIRLA_VRM':str(a.girl_vrm.resolve(strict=True)),'ANIMAKE_AKANE_PATCH':str(a.akane_patch.resolve(strict=True)),'ANIMAKE_REPO':str(a.repo.resolve(strict=True)),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
for n in ('prepare.py','fit.py','evaluate.py'):subprocess.run([sys.executable,n],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,h in l['e16_exact_files'].items():assert sha(O/n)==h,(n,sha(O/n),h)
a=json.loads((H/'fit-receipt.json').read_text());b=json.loads((O/'fit/fit-receipt.json').read_text());assert a['exact_e15_sheet_operator_sha256']==l['e15_original_fit_source_sha256'] and b['exact_e15_sheet_operator_sha256']==sha(E15/'fit.py')
for k in ['A_proxy_wall_s','B_backproject_wall_s','matched_both_sheet_wall_s','exact_e15_sheet_operator_sha256']:a.pop(k);b.pop(k)
assert a==b
a=json.loads((H/'result.json').read_text());b=json.loads((O/'actual-eval/result.json').read_text());assert b['frozen_fit_receipt_sha256']==sha(O/'fit/fit-receipt.json');a.pop('frozen_fit_receipt_sha256');b.pop('frozen_fit_receipt_sha256');assert a==b
print('PASS 22 exact native train packet, support, candidate/rails and actual figure files; complete all-case report normalized only actual wall time and source path receipt linkage.')
