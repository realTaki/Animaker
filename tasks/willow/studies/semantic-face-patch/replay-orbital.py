"""Replay the actual historical original Willow role orbital diagnosis.
The explicit previous output is a fully replayed historical continuous-face
study plus Q10/e1 stock bake/capture; this entry does not recreate source-data
assets, retrain other experiments, or claim a new held-view test."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--previous-output',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();src=a.previous_output.resolve();out=a.out.resolve()
 if not src.is_dir()or out.exists()or out==HERE or HERE in out.parents:raise ValueError('Provide verified historical output and a fresh private output directory outside code')
 r=json.loads((HERE/'orbital-role-receipt.json').read_text())
 for n,z in json.loads((HERE/'orbital-role-lineage.json').read_text())['files'].items():
  if sha(HERE/n)!=z['current_sha256']:raise RuntimeError('Source lineage mismatch: '+n)
 for n,d in r['inputExactHistoricalSha256'].items():
  if sha(src/n)!=d:raise RuntimeError('Exact historical input mismatch: '+n)
 out.mkdir(parents=True)
 for n in r['inputExactHistoricalSha256']:shutil.copyfile(src/n,out/n)
 e=dict(os.environ,ANIMAKE_WILLOW_STUDY_DIR=str(out),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 for n in ['continuous-ear-appearance.py','continuous-ear-portable.py','continuous-eye-depth-repair.py','continuous-broad-orbit.py','continuous-broad-orbit-pigment.py']:
  subprocess.run([sys.executable,str(HERE/n)],cwd=ROOT,env=e,check=True)
 actual={n:sha(out/n)for n in r['expectedActualGlbSha256']}
 exact={n:d==r['expectedActualGlbSha256'][n]for n,d in actual.items()}
 (out/'orbital-replay-summary.json').write_text(json.dumps({'scope':'Actual geometry/standard glTF replay, visual capture not repeated.','actualGlbSha256':actual,'matchesHistorical':exact},indent=2)+'\n')
 print(sum(exact.values()),'/',len(exact),'historical GLBs exact')
 if not all(exact.values()):raise RuntimeError('Historical result differs')
if __name__=='__main__':main()
