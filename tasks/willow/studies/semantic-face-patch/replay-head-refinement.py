"""Replay the actual original Willow lower-face C2 negative and coupled WIP.
Requires prior *exact* role orbital replay outputs. Reconstructs the exact
original direct Q7/e3 Willow fitted compact q prior using committed Free.curves,
not re-fitting Q7 or claiming new measurements. No dense Head construction.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,runpy,numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--previous-output',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--q7-root',type=Path,default=ROOT,help='Existing same historical repo tree containing exact Q7/e3 run.py and section_rows');a=p.parse_args()
 src=a.previous_output.resolve();out=a.out.resolve();qroot=a.q7_root.resolve()
 if not src.is_dir()or out.exists()or out==HERE or HERE in out.parents:raise ValueError('Need verified historical input and fresh private output dir')
 r=json.loads((HERE/'jaw-role-receipt.json').read_text());g=json.loads((HERE/'jaw-q7e3-frozen-guide.json').read_text())
 if sha(HERE/'jaw-q7e3-frozen-guide.json')!=r['frozenQ7GuideMetadataSha256']:raise RuntimeError('Q7 guide metadata checksum changed')
 for n,z in json.loads((HERE/'jaw-role-lineage.json').read_text())['files'].items():
  if sha(HERE/n)!=z['current_sha256']:raise RuntimeError('Original source lineage mismatch: '+n)
 for n,d in r['inputExactHistoricalSha256'].items():
  if sha(src/n)!=d:raise RuntimeError('Exact historical input mismatch: '+n)
 code=qroot/'researches/Q7/e3/run.py';section=qroot/'base/fit/section_rows.py'
 if sha(code)!=g['upstreamCodeSha256']or sha(section)!=g['upstreamSectionRowsSha256']:raise RuntimeError('Expected exact Q7 historical source tree. Use --q7-root to choose that checkout.')
 mod=runpy.run_path(str(code));free=mod['Free']('Willow',g['sourceKeptHeightRawPx']);y=np.arange(0,free.H)
 assert np.array_equal(free.k,g['curveParameterK'])and np.array_equal(free.nose,g['noseStations'])
 (w,front,back,c,power),ridge=free.curves(np.asarray(g['q']),y)
 runtime=g.pop('runtimeSec');g['actualCurveSamples']=np.column_stack([y,w,front,back,c,power,ridge]).tolist();g['runtimeSec']=runtime
 out.mkdir(parents=True)
 for n in r['inputExactHistoricalSha256']:shutil.copyfile(src/n,out/n)
 guide=out/'continuous-jaw-q7e3-coarse-guide.json';guide.write_text(json.dumps(g,indent=2)+'\n')
 if sha(guide)!=r['actualOriginalReceiptSha256'][guide.name]:raise RuntimeError('Frozen original sampled Q7 support is not byte-exact; inspect numeric environment')
 e=dict(os.environ,ANIMAKE_WILLOW_STUDY_DIR=str(out),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 for n in ['continuous-jaw-meridians.py','continuous-jaw-coupled.py','continuous-jaw-region-check.py']:
  subprocess.run([sys.executable,str(HERE/n)],cwd=ROOT,env=e,check=True)
 # Initial actual ear C-shape rejected by whole strict geometry, expected.
 failed=subprocess.run([sys.executable,str(HERE/'continuous-ear-relief.py')],cwd=ROOT,env=e)
 failedReceipt=out/'continuous-ear-relief-receipt.json'
 if failed.returncode==0 or sha(failedReceipt)!=r['actualOriginalReceiptSha256'][failedReceipt.name] or (out/'continuous-ear-relief.glb').exists():
  raise RuntimeError('Expected exact known front/back crossing rejection')
 for n in ['continuous-ear-clearance.py','continuous-head-wip-merge.py']:
  subprocess.run([sys.executable,str(HERE/n)],cwd=ROOT,env=e,check=True)
 actual={n:sha(out/n)for n in r['expectedActualGlbSha256']};exact={n:d==r['expectedActualGlbSha256'][n]for n,d in actual.items()}
 rr=out/'continuous-jaw-region-check.json';regionExact=sha(rr)==r['actualOriginalReceiptSha256'][rr.name]
 (out/'jaw-replay-summary.json').write_text(json.dumps({'scope':'Geometry/actual stored-GLB contour replay including exact expected negative ear and same-carrier merge. Original ordinary screenshot not recreated.','frozenQ7SampleGuideExact':True,'actualGlbSha256':actual,'matchesHistorical':exact,'actualIndependentRegionReceiptSha256':sha(rr),'actualIndependentRegionReceiptExact':regionExact},indent=2)+'\n')
 print(sum(exact.values()),'/',len(exact),'historical GLBs exact; region receipt exact',regionExact)
 if not all(exact.values())or not regionExact:raise RuntimeError('Historical role output differs')
if __name__=='__main__':main()
