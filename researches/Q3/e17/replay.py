"""Reproduce actual rank-only source-free fitted support and held metrics with saved C/D observations, no model calls."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil,ast
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
def fnsha(p,n):
 s=p.read_text();q=next(q for q in ast.parse(s).body if isinstance(q,ast.FunctionDef)and q.name==n);return hashlib.sha256(ast.get_source_segment(s,q).encode()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--e13-replay',type=Path,required=True);p.add_argument('--e11-replay',type=Path,required=True);p.add_argument('--e15-report',type=Path,required=True);p.add_argument('--e16-replay',type=Path,required=True);p.add_argument('--C-replay',type=Path,required=True);p.add_argument('--C-report',type=Path,required=True);p.add_argument('--D-replay',type=Path,required=True);p.add_argument('--girl-vrm',type=Path,required=True);p.add_argument('--akane-patch',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();E13=a.e13_replay.resolve(strict=True);E11=a.e11_replay.resolve(strict=True);E15=a.e15_report.resolve(strict=True);E=a.e16_replay.resolve(strict=True);C=a.C_replay.resolve(strict=True);CR=a.C_report.resolve(strict=True);D=a.D_replay.resolve(strict=True);assert sha(E13/'result.json')==l['e13_audit_sha256']and sha(E/'train/camera.json')==l['e16_camera_sha256'];assert sha(D/'prepared/safe-visible-mask.npz')==l['D_safe_mask_sha256']and sha(D/'qualification/A-safe-support.npz')==l['D_A_safe_support_sha256'];assert sha(CR/'ai-depth-sheet.png')==l['C_actual_generated_depth_sha256']and sha(D/'inference/inference-receipt.json')==l['D_actual_inference_receipt_sha256'];assert fnsha(C/'qualify.py','parse')==l['C_qualifier_parser_function_sha256'] and fnsha(E11/'fit.py','farthest')==l['e11_fps_function_sha256'] and fnsha(E15/'fit.py','sections')==l['e15_sections_function_sha256'] and fnsha(E/'fit.py','shared_frame')==l['e16_frame_function_sha256'];assert all(fnsha(E/'evaluate.py',k)==v for k,v in l['e16_evaluator_functions'].items())
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('prepare.py','fit.py','evaluate.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_E13_REPLAY':str(E13),'ANIMAKE_E11_REPLAY':str(E11),'ANIMAKE_E15_REPORT':str(E15),'ANIMAKE_E16_REPLAY':str(E),'ANIMAKE_C_REPLAY':str(C),'ANIMAKE_C_REPORT':str(CR),'ANIMAKE_D_REPLAY':str(D),'ANIMAKE_GIRLA_VRM':str(a.girl_vrm.resolve(strict=True)),'ANIMAKE_AKANE_PATCH':str(a.akane_patch.resolve(strict=True)),'ANIMAKE_REPO':str(a.repo.resolve(strict=True)),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
for n in ('prepare.py','fit.py','evaluate.py'):subprocess.run([sys.executable,n],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,h in l['exact_artifacts'].items():assert sha(O/n)==h,(n,sha(O/n),h)
a=json.loads((H/'fit-receipt.json').read_text());b=json.loads((O/'fit/fit-receipt.json').read_text())
for k in ('A','C','D'):a['arms'][k].pop('total_fit_seconds');b['arms'][k].pop('total_fit_seconds')
assert a==b
a=json.loads((H/'result.json').read_text());b=json.loads((O/'actual-eval/result.json').read_text());assert b['fit_receipt_sha256']==sha(O/'fit/fit-receipt.json');a.pop('fit_receipt_sha256');b.pop('fit_receipt_sha256')
for k in ('A','C','D'):a['arms'][k]['fit_record'].pop('total_fit_seconds');b['arms'][k]['fit_record'].pop('total_fit_seconds')
assert a==b
print('PASS 28 exact observation, candidate/point/rail/figure artifacts; all fits/results normalized only elapsed fit times and linked receipt.')
