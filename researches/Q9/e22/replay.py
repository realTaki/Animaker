"""Reproduce actual source observation and both numerical fits from separately obtained source; no model calls."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();L=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser()
for k in ('akane-patch','repo','out','e20-replay-run'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();assert sha(a.akane_patch)==L['akane_patch_zip_sha256'];assert sha(Path('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'))==L['font_sha256']
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700);R=O/'run';R.mkdir()
for k,q in L['git_read_only_helpers'].items():
 b=subprocess.check_output(['git','show',q['commit']+':'+q['repo_path']],cwd=a.repo);assert hashlib.sha256(b).hexdigest()==q['sha256'],k
 f=O/k;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b)
for n in ('prepare.py','fit.py','evaluate.py','context-board.py','protocol.md','source-preseal.sha256','full-prereg.sha256'):shutil.copyfile(H/n,R/n)
assert sha(a.e20_replay_run/'private'/'actual-native-grid.npz')==L['e20_disjoint_source_grid_sha256']
env={**os.environ,'ANIMAKE_E20_PRIVATE_GRID':str((a.e20_replay_run/'private'/'actual-native-grid.npz').resolve()),'ANIMAKE_AKANE_PATCH':str(a.akane_patch.resolve()),'ANIMAKE_DONOR_HELPERS':str(O/'animake-siroinosotai62'),'ANIMAKE_RENDER_HELPERS':str(O/'animake-q3e11-visible-parts-62'/'frozen'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
def run(n):subprocess.run([sys.executable,n],cwd=R,env=env,check=True)
run('prepare.py')
for n in ('source-preseal.sha256','full-prereg.sha256'):
 for line in (R/n).read_text().splitlines():
  h,f=line.split(None,1);assert sha(R/f)==h,(n,f)
run('fit.py')
paths=[R/'fit/fit-index.json',R/'fit/observation-admission.json']
(R/'observed-fit-seal.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(R)}\n'for p in paths))
run('evaluate.py');run('context-board.py')
for f,s in L['actual_exact_expected_files'].items():assert sha(R/f)==s,f
timing={'actual_fit_wall_seconds','actual_train_raster_and_QA_wall_seconds','fit_index_sha256'}
def norm(x):
 if isinstance(x,dict):return {k:norm(v)for k,v in x.items()if k not in timing}
 if isinstance(x,list):return [norm(v)for v in x]
 return x
old=json.loads((H/'fit-index.json').read_text());new=json.loads((R/'fit/fit-index.json').read_text());assert norm(old)==norm(new)
for ln in (H/'observed-fit-seal.sha256').read_text().splitlines():
 h,p=ln.split(None,1);assert sha(H/Path(p).name)==h
x=json.loads((H/'result.json').read_text());y=json.loads((R/'actual-eval/result.json').read_text());assert sha(H/'result.json')==L['original_result_sha256']
assert x['fit_index_sha256']==sha(H/'fit-index.json')and y['fit_index_sha256']==sha(R/'fit/fit-index.json');assert norm(x)==norm(y)
receipt={'status':'PASS','exact_files_count':len(L['actual_exact_expected_files']),'actual_exact_files':L['actual_exact_expected_files'],'all_observed_admission_marks_and_metrics_exact':True,'all_fit_and_held_scores_exact':True,'original_prefit_and_preheld_seals_verified':True,'original_result_sha256':L['original_result_sha256'],'replay_result_sha256':sha(R/'actual-eval/result.json'),'only_timing_and_verified_links_normalized':sorted(timing)}
(O/'independent-replay.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n');print('PASS',receipt['exact_files_count'],'exact native/observed/fit/figure files plus all score/geometry gates.')
