"""Source-only portable replay of the exact frozen method. Private inputs/artifacts remain external."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PUBLIC_PARENT_SHA='5e7b3e9fd27b6b9a8bf87f19071997a6f1c00f3f6d0c452197f0531880c14a91'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 for name in ('workdir','parent-run','parent-receipt','e9-code','runtime','model','source'):ap.add_argument('--'+name,type=Path,required=True)
 ap.add_argument('--rgb',type=Path,nargs=2,required=True);a=ap.parse_args()
 w=a.workdir.resolve();ep=a.parent_run.resolve();receipt=a.parent_receipt.resolve();e9=a.e9_code.resolve();rgb=[p.resolve() for p in a.rgb];source=a.source.resolve();model=a.model.resolve()
 for line in (ROOT/'code/prereg.sha256').read_text().splitlines():
  h,name=line.split(maxsplit=1);assert sha(ROOT/'code'/name)==h
 p=json.load(open(ROOT/'code/protocol.json'))
 assert sha(receipt)==PUBLIC_PARENT_SHA
 F=json.load(open(receipt));assert F['originalFrozenFileSHA256']==p['parent_freeze']
 assert sha(ep/'fit_depth.py')==p['parent_fit_source'] and sha(ep/'observations/receipt.json')==F['sourceObservationSHA256']
 for name,h in F['files'].items():assert sha(ep/name)==h,name
 assert sha(model)==p['model']['export_sha256'] and sha(source)==p['known_source_eval_only'] and [sha(x) for x in rgb]==p['source_rgb_sha']
 w.mkdir(parents=True,exist_ok=False)
 # Private symlink-only parent view; never mutate original receipts or arrays.
 v=w/'parent';v.mkdir();(v/'candidate').mkdir()
 for name in F['files']:
  assert name.startswith('candidate/')
  (v/name).symlink_to(ep/name)
 for name in ('fit_depth.py','protocol.json','observations'):(v/name).symlink_to(ep/name)
 (v/'candidate/freeze.json').symlink_to(receipt)
 for f in (ROOT/'code').iterdir():shutil.copy2(f,w/f.name)
 # Hash-bound canonical receipt maps to identical original numeric assets. A narrow copied-code condition admits the redaction.
 replacements={
  'fit_predictor.py':("assert sha(f)==P['parent_freeze'];F=json.loads(f.read_text())",
  "assert sha(f) in (P['parent_freeze'], '"+PUBLIC_PARENT_SHA+"');F=json.loads(f.read_text());assert F.get('originalFrozenFileSHA256',sha(f))==P['parent_freeze']"),
  'evaluate_predictor.py':("assert sha(oldp)==P['parent_freeze']==F['parent_freeze_sha256'];old=json.loads(oldp.read_text())",
  "assert sha(oldp) in (P['parent_freeze'], '"+PUBLIC_PARENT_SHA+"') and P['parent_freeze']==F['parent_freeze_sha256'];old=json.loads(oldp.read_text());assert old.get('originalFrozenFileSHA256',sha(oldp))==P['parent_freeze']")
 }
 transforms={}
 for file,(before,after) in replacements.items():
  f=w/file;x=f.read_text();assert x.count(before)==1;old=sha(f);f.write_text(x.replace(before,after));transforms[file]=dict(original_sha256=old,portable_sha256=sha(f),original_text=before,portable_text=after)
 (w/'receipt-check-transform.json').write_text(json.dumps(transforms,indent=2))
 env=dict(os.environ,PYTHONPATH=str(a.runtime.resolve()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def run(name,*args):subprocess.run([sys.executable,str(w/name),*map(str,args)],cwd=w,env=env,check=True)
 run('infer_predictor.py','--model',model,'--rgb',*rgb,'--output',w/'private-inference')
 run('fit_predictor.py','--original',v,'--e9',e9,'--inference',w/'private-inference','--output',w/'private-frozen')
 run('evaluate_predictor.py','--original',v,'--e9',e9,'--inference',w/'private-inference','--frozen',w/'private-frozen','--source',source,'--output',w/'results')
 R=json.load(open(w/'results/result.json'));old=json.load(open(ROOT/'results/result.json'))
 for field in ('predictorVsImageGenGates','jointVsNormalGates'):assert R[field]==old[field]
 maxerror=0.
 # Absolute tolerance 0.05mm and 0.001 fraction for CPU math/platform differences, no threshold retuning.
 for field in ('observedSummary','nearHeldSummary','outOfSpanSummary'):
  for arm,rec in old[field].items():
   received=R[field][arm]
   assert received['nonempty']==rec['nonempty']
   for k,tol in [('MAE',.05),('coverage',.001),('overdraw',.001)]:
    if rec[k] is None or received[k] is None:assert rec[k]==received[k];continue
    err=abs(rec[k]-received[k]); assert err<=tol,(field,arm,k,err)
    if k=='MAE':maxerror=max(maxerror,err)
 print('Portable replay matched gates and all aggregate measurements; max mean depth difference mm',maxerror)
if __name__=='__main__':main()
