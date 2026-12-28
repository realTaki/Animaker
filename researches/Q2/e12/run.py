"""Fresh private Q2/e12 source-backed replay. Reuses exact Q2/e9 code and prior outputs."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--workdir',type=Path,required=True);a.add_argument('--e9-code',type=Path,required=True);a.add_argument('--e9-run',type=Path,required=True);a.add_argument('--source',type=Path,required=True);a.add_argument('--prepare-only',action='store_true');a=a.parse_args()
 a.e9_code=a.e9_code.resolve();a.e9_run=a.e9_run.resolve();a.source=a.source.resolve();w=a.workdir.resolve()
 for p,h in [(a.source,'e3e750f228bedfb8e1bbde460fa3cd13a10ab8801cfc215329dacab875b784e6'),(a.e9_code/'fit.py','5a5b2e85acab46d99166659f67fcc51683c0aeaf63eb446e873c6b61568cfdb6'),(a.e9_code/'prepare.py','abf0dee6c7aff7fa0469f67d401227646d12131e9caa711fe06ad840ffea5b90'),(a.e9_code/'evaluate.py','f04e49b04f402b7582e67e4e6301ec0fdd64f348f1078c8fd653029532899817'),(R/'inputs'/'depth-yaw000.png','6f5a05c7b887944a4e65f9036450a85bdfbdebe11d8308e94c24ec606dca6de1'),(R/'inputs'/'depth-yaw-p045.png','74a699c6d5008f0acecbb43f7557bbe92748e36dbac748b06a1fa3b63d34f472')]:
  assert sha(p)==h,p.name
 w.mkdir(parents=True,exist_ok=False)
 for p in (R/'code').iterdir():shutil.copy2(p,w/p.name)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 def call(file,*args):subprocess.run([sys.executable,str(w/file),*map(str,args)],cwd=w,env=env,check=True)
 call('prepare_observations.py','--e9',a.e9_run)
 assert sha(w/'observations'/'receipt.json')==sha(R/'receipts'/'sanitized-observation-receipt.json')
 if a.prepare_only:return
 call('fit_depth.py','--e9-code',a.e9_code,'--depth-front',R/'inputs'/'depth-yaw000.png','--depth-oblique',R/'inputs'/'depth-yaw-p045.png')
 original=json.load(open(R/'receipts'/'candidate-freeze-public.json'));new=json.load(open(w/'candidate'/'freeze.json'));assert new['files']==original['files'],'Actual private candidate array digest mismatch'
 call('evaluate_depth.py','--e9-code',a.e9_code,'--source',a.source)
 expected=json.load(open(R/'results'/'result.json'));got=json.load(open(w/'evaluation'/'result.json'))
 for k in ['gates','overallNumeric','observedSummary','nearHeldSummary','outOfSpanHeldSummary','observed','held']:
  assert expected[k]==got[k],f'Actual replay result mismatch {k}'
 print('Exact stored candidate arrays and all actual numerical results reproduced. Wall time and private paths differ.')
if __name__=='__main__':main()
