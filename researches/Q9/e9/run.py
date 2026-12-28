"""Single actual native hand comparison replay from exact historical external user source and earlier shared code."""
import argparse,hashlib,json,os,subprocess,sys,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def strip(x):
 if isinstance(x,dict):return {k:strip(v) for k,v in x.items() if k not in ('seconds','freezeSHA256')}
 if isinstance(x,list):return [strip(v) for v in x]
 return x
def verify():
 c=load(R/'receipts'/'freeze.json');red=load(R/'code'/'public-plan-redaction.json');p=load(R/'code'/'prospective-plan.json')
 assert red['originalPlanSHA256']==c['files']['prospective-plan.json'] and red['publicPlanSHA256']==sha(R/'code'/'prospective-plan.json') and 'privateLibraryID' not in p['userReference']
 for k,v in c['files'].items():
  if not k.startswith(('candidate/','source/')) and k!='prospective-plan.json':assert sha(R/'code'/k)==v,k
 repair=load(R/'code'/'eval-interface-repair.json');assert sha(R/'code'/'evaluate_physical.py')==repair['originalSHA256'] and sha(R/'code'/'evaluate_physical_fixed.py')==repair['fixedSHA256']
 assert (R/'code'/'evaluate_physical.py').read_text().replace(repair['changedOld'],repair['changedNew'])==(R/'code'/'evaluate_physical_fixed.py').read_text()
 return p,c
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--native-helper',type=Path,required=True);ap.add_argument('--qem',type=Path,required=True);ap.add_argument('--strict-gate',type=Path,required=True);ap.add_argument('--workdir',type=Path);ap.add_argument('--blender',type=Path);ap.add_argument('--native-render',action='store_true');ap.add_argument('--raster-source',type=Path);ap.add_argument('--raster-binary',type=Path);ap.add_argument('--verify-inputs-only',action='store_true');a=ap.parse_args()
 p,c=verify();a.source=a.source.resolve();a.native_helper=a.native_helper.resolve();a.qem=a.qem.resolve();a.strict_gate=a.strict_gate.resolve()
 vi=p['actualInputs'];assert sha(a.source)==vi['sourceGLBSHA256'] and sha(a.qem)==vi['existingConstrainedQEMImplementationSHA256'] and sha(a.strict_gate)==vi['historicalStrictGateSHA256']
 assert sha(a.native_helper)==load(R/'receipts'/'source-preflight.json')['sourceHelperSHA256']
 if a.verify_inputs_only:print('Exact source/native helper/QEM/strict gate, original recorded files and sole private-plan redaction verified. No fit.');return
 assert a.workdir and a.blender
 w=a.workdir.resolve();w.mkdir(parents=True,exist_ok=False)
 for f in (R/'code').iterdir():shutil.copy2(f,w/f.name)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def run(cmd):subprocess.run(cmd,cwd=w,env=env,check=True)
 def py(f,*args):run([sys.executable,str(w/f),*map(str,args)])
 def bl(f,*args):run([str(a.blender.absolute()),'-b','-t','2','--python-exit-code','2','--python',str(w/f),'--',*map(str,args)] if args else [str(a.blender.absolute()),'-b','-t','2','--python-exit-code','2','--python',str(w/f)])
 py('prepare.py',a.source,a.native_helper);assert sha(w/'source'/'source-receipt.json')==sha(R/'receipts'/'source-preflight.json')
 py('construct_A.py',a.qem);bl('construct_B.py');bl('map_attributes.py');py('export_native.py',a.source,a.native_helper)
 for k in ('A','B'):assert sha(w/'candidate'/f'{k}-native.glb')==c['actualNative'][k],'Actual native byte replay differs'
 py('freeze_replay.py');(w/'evaluation').mkdir();py('evaluate_physical_fixed.py',a.source,a.native_helper,a.strict_gate);bl('score_bvh.py');py('audit_cuff.py')
 for k in ('physical.json','bvh.json','cuff-readback.json'):assert strip(load(w/'evaluation'/k))==strip(load(R/'results'/k)),k
 if a.native_render:
  assert a.raster_source or a.raster_binary
  old='e3039274d65e49e8a9eb4384a0f8e147af8449670d698dec07fe1161878ba010'
  if a.raster_binary:raster=a.raster_binary.resolve();assert sha(raster)==old
  else:
   assert sha(a.raster_source)=='c1055f23e252fe116e87c22a4a105b12fef0ed5f9b13c91afddbb10b797238e2';raster=w/'cpu_raster.so'
   run(['g++','-O3','-shared','-fPIC',str(a.raster_source.resolve()),'-o',str(raster)])
   if sha(raster)!=old:
    f=w/'raster_views.py';s=f.read_text();assert old in s;f.write_text(s.replace(old,sha(raster)))
    (w/'renderer-adapter.json').write_text(json.dumps(dict(sameSourceSHA256=sha(a.raster_source),originalBinarySHA256=old,actualBinarySHA256=sha(raster),changed='post-only actual renderer compiled binary digest assertion'),indent=2))
  py('raster_views.py',raster)
  for k in ('source','A','B'):bl('capture_native.py','--source',a.source,'--arm',k)
  py('verify_native.py',a.source,a.native_helper);assert load(w/'evaluation'/'native-readback.json')['actualNativeGate'];py('compose.py')
  print('New stock captures require fresh scope review; stored author visual decision historical.')
 print('Exact native A/B byte identity and actual sampled geometric replay verified.')
if __name__=='__main__':main()
