"""One actual private end-to-end replay with external exact user role GLBs, no asset redistribution."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def freeze(w):
 files=['prospective-plan.json','prospective-plan.sha256','prospective-plan.utc','native.py','bake.py','evaluate.py','capture_native.py','verify_native.py','prereg-code.sha256','prereg-code.utc','candidate/retarget.glb','candidate/bake-receipt.json']
 q=load(w/'prospective-plan.json');data={'frozenUTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'source':q['source']['glbSHA256'],'target':q['target']['glbSHA256'],'files':{n:sha(w/n)for n in files}}
 (w/'candidate'/'freeze.json').write_text(json.dumps(data,indent=2)+'\n')
def strip(x):
 if isinstance(x,dict):return {k:strip(v)for k,v in x.items() if k not in ['freezeSHA256','originalAggregateSourceSHA256','timingSeconds','visualReview']}
 if isinstance(x,list):return [strip(v)for v in x]
 return x
def comparable(a,b,path=''):
 if isinstance(a,float) and isinstance(b,(float,int)):return abs(a-b)<=max(1e-9,1e-8*abs(a))
 if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(comparable(x,y,path)for x,y in zip(a,b))
 if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(comparable(a[k],b[k],path+'/'+k)for k in a)
 return a==b
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--target',type=Path,required=True);ap.add_argument('--strict-gate',type=Path,required=True);ap.add_argument('--blender',type=Path,required=True);ap.add_argument('--workdir',type=Path);ap.add_argument('--verify-inputs-only',action='store_true');a=ap.parse_args()
 p=load(R/'code'/'prospective-plan.json');f=load(R/'receipts'/'freeze.json');historic=load(R/'results'/'aggregate-results.json')
 for k,v in f['files'].items():
  if not k.startswith('candidate/'):assert sha(R/'code'/k)==v,(k,'historical locked file')
 assert sha(R/'receipts'/'bake-receipt.json')==f['files']['candidate/bake-receipt.json']
 for k,expect in [(a.source,p['source']['glbSHA256']),(a.target,p['target']['glbSHA256']),(a.strict_gate,p['sharedTools']['canonicalStrictGateSHA256']),(a.blender,p['sharedTools']['blenderSHA256'])]:assert sha(k)==expect,(k,sha(k),expect)
 assert sha(R/'results'/'actual-native-comparison.jpg')==historic['originalAggregateSourceSHA256']['authorBoard']
 assert sha(R/'receipts'/'native-verification.json')==historic['originalAggregateSourceSHA256']['nativeVerification']
 assert sha(R/'receipts'/'native-receipt.json')==historic['originalAggregateSourceSHA256']['nativeReceipt']
 print('Exact external role GLBs, existing strict gate, stock Blender and original candidate-code lineage verified.',flush=True)
 if a.verify_inputs_only:return
 assert a.workdir and not a.workdir.exists();w=a.workdir.resolve();w.mkdir(parents=True)
 for p0 in (R/'code').iterdir():shutil.copy2(p0,w/p0.name)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def run(cmd):subprocess.run(cmd,cwd=w,env=env,check=True)
 def py(f,*x):run([sys.executable,str(w/f),*map(str,x)])
 py('bake.py','--source',a.source.resolve(),'--target',a.target.resolve());assert sha(w/'candidate'/'retarget.glb')==historic['candidateSHA256'],'Exact actual candidate GLB changed'
 freeze(w)
 py('evaluate.py','--target',a.target.resolve(),'--strict-gate',a.strict_gate.resolve())
 run([str(a.blender.absolute()),'-b','-t','2','--python-exit-code','2','--python',str(w/'capture_native.py')])
 q=load(w/'native-version-adapter.json');v=(w/'verify_native.py').read_text();assert hashlib.sha256(v.encode()).hexdigest()==q['oldScriptSHA256'] and v.count(q['exactOld'])==1
 v=v.replace(q['exactOld'],q['exactNew']);assert hashlib.sha256(v.encode()).hexdigest()==q['newScriptSHA256'];(w/'verify_native_fixed.py').write_text(v)
 py('verify_native_fixed.py');py('source_align.py','--source',a.source.resolve());py('compose.py');py('compact_results.py','--output',w/'evaluation'/'aggregate-results.json')
 now=load(w/'evaluation'/'aggregate-results.json')
 assert comparable(strip(now),strip(historic)),'Actual aggregate metrics or guard outcomes differ'
 print('Exact actual candidate and recorded numeric results reproduced. Historical result is strict negative. Fresh image review remains separate.')
if __name__=='__main__':main()
