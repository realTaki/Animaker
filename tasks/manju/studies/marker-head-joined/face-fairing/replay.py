"""Verify exact external input lineage, optionally replay in a fresh local output."""
import argparse,datetime,json,os,shutil,subprocess,sys
from pathlib import Path
from common import sha,dump
D=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('input','preflight','notes','acquisition','baseline-eval','renderer','qa-dir'):
  p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--replay-out',type=Path,help='explicit fresh private output; omitted = input verification only');a=p.parse_args()
 protocol=json.loads((D/'protocol.json').read_text());lock=json.loads((D/'fit-lock.json').read_text());freeze=json.loads((D/'candidate-freeze.json').read_text())
 for n,h in lock['sourceHashes'].items():
  if sha(D/n)!=h: raise ValueError('changed original driver: '+n)
 if sha(D/'fit-lock.json')!=freeze['files']['fit-lock.json']:raise ValueError('changed original fit lock')
 actual={}
 roster={'glb':a.input,'preflight':a.preflight,'e17Notes':a.notes,'acquisitionEvaluationOnly':a.acquisition,'baselineEvaluation':a.baseline_eval,'renderer':a.renderer,'strictGate':a.qa_dir/'strict_crossing_gate.py','meshReport':a.qa_dir/'mesh_report.py','posedGLB':a.qa_dir/'posed_glb.py'}
 expected={**protocol['input'],'posedGLB':'1c3e2f2ac78c3c2430c27da704a6898df54e47598de89bd44da73562606eff60'}
 for key,path in roster.items():
  actual[key]=sha(path)
  if actual[key]!=expected[key]:raise ValueError('input mismatch: '+key)
 original=json.loads((D/'result.json').read_text())
 for n in ('preflight-fit.json','fit-receipt.json'):
  if sha(D/n)!=freeze['files'][n]:raise ValueError('changed stored receipt: '+n)
 if sha(D/'actual-comparison.jpg')!=original['boardSHA256']:raise ValueError('changed actual board')
 print(json.dumps({'verifiedExternalInputHashes':actual,'originalCandidateSHA256':freeze['files']['candidate-fair.glb'],'storedResultSHA256':sha(D/'result.json'),'mode':'input verification only' if a.replay_out is None else 'explicit replay'},indent=2),flush=True)
 if a.replay_out is None:return
 out=a.replay_out.absolute()
 if out.exists() and (not out.is_dir() or any(out.iterdir())):raise ValueError('replay-out must be absent or empty')
 out.mkdir(parents=True,exist_ok=True)
 env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
 def run(script,args):subprocess.run([sys.executable,str(D/script),*[str(t) for t in args]],env=env,check=True)
 fit=['--input',a.input,'--preflight',a.preflight,'--notes',a.notes,'--out',out]
 run('fit.py',[*fit,'--prepare-only'])
 for n,h in [('preflight-fit.json',lock['preflightSHA256']),('anchor-map-private.json',lock['anchorMapSHA256'])]:
  if sha(out/n)!=h:raise ValueError('reconstructed observation mismatch: '+n)
 shutil.copyfile(D/'fit-lock.json',out/'fit-lock.json')
 run('fit.py',fit)
 if sha(out/'candidate-fair.glb')!=freeze['files']['candidate-fair.glb']:raise ValueError('replayed candidate bytes differ; stop')
 dump(out/'candidate-freeze.json',{'scope':'Explicit reproduction after historical experiment, exact candidate verified; only new runtime/timestamp.','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{n:sha(out/n) for n in freeze['files']},'heldEvaluationNotCreated':True})
 run('evaluate.py',['--input',a.input,'--preflight',a.preflight,'--acquisition',a.acquisition,'--baseline-eval',a.baseline_eval,'--renderer',a.renderer,'--qa-dir',a.qa_dir,'--out',out])
 now=json.loads((out/'result.json').read_text())
 for k in ('physical','edgeAngles','means','heldWorstContourIncreasePx','gate','allNumericPass','rows','boardSHA256'):
  if now[k]!=original[k]:raise ValueError('replay readback mismatch: '+k)
 run('posthoc-diagnose.py',['--input',a.input,'--candidate',out/'candidate-fair.glb','--output',out/'posthoc-diagnosis.json'])
 if sha(out/'posthoc-diagnosis.json')!=sha(D/'posthoc-diagnosis.json'):raise ValueError('post-fit diagnosis mismatch')
 print('Exact candidate, numeric/physical/board readback and post-fit diagnostic verified. Runtime/timestamp differ by design.')
if __name__=='__main__':main()
