"""Exact locked local replay; external source and model artifacts are supplied by caller."""
import argparse,hashlib,os,shutil,subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
for k in ['asset','gnm-root','mapper-root','identity','strict-gate','node-modules','out']:p.add_argument('--'+k,type=Path,required=True)
args=p.parse_args()
# New run directory, never overwrite source, public result or prior run.
a={k.replace('_','-'):v.resolve() for k,v in vars(args).items()};out=a['out'];out.mkdir(exist_ok=False)
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
lock=(ROOT/'final-source-lock.sha256').read_text().splitlines()
for row in lock:
 h,name=row.split();assert sha(ROOT/name)==h,name;shutil.copyfile(ROOT/name,out/name)
for name in ['verify_native_controls.py','make_board.py','uncertainty_diagnostic.py']:
 shutil.copyfile(ROOT/name,out/name)
(out/'node_modules').symlink_to(a['node-modules'],target_is_directory=True)
env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(a['gnm-root']/'upstream'),str(a['gnm-root']/'deps'),env.get('PYTHONPATH','')]);env.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
def run(*x):
 print('+',' '.join(map(str,x)),flush=True);subprocess.run([str(y) for y in x],cwd=out,env=env,check=True)
asset=['--asset',a['asset']];model=['--glr',a['gnm-root']/'weights/glr_head_small.tflite','--glr-metadata',a['gnm-root']/'weights/glr_metadata.json','--shape',a['gnm-root']/'weights/gnm_head.npz','--mapper',a['mapper-root']/'model.tflite','--mapper-metadata',a['mapper-root']/'metadata.json','--identity',a['identity']]
py=sys.executable
run('g++','-O3','-shared','-fPIC','raster.cpp','-o','raster.so')
run(py,'render_actual.py',*asset,'--stage','calibration','--out','calibration')
run(py,'fit_expression.py',*asset,*model,'--calibration','calibration','--out','calibrated')
run(py,'render_actual.py',*asset,'--stage','held','--out','held','--calibration-freeze','calibrated/freeze.json')
run(py,'fit_expression.py',*asset,*model,'--calibration','calibration','--calibration-freeze','calibrated/freeze.json','--observations','held/observations','--out','predicted')
run(py,'export_motion.py',*asset,'--predictions','predicted','--truth','held/eval-only','--out','motion')
run('node','standard_readback.mjs','motion','readback')
run(py,'evaluate.py',*asset,'--observations','held/observations','--truth','held/eval-only','--predictions','predicted','--calibration','calibrated/freeze.json','--motion','motion','--readback','readback','--strict-gate',a['strict-gate'],'--out','evaluation')
run(py,'verify_native_controls.py','readback','evaluation/native-control-check.json')
run(py,'uncertainty_diagnostic.py','.')
run(py,'make_board.py','.')
print('Replay complete:',out/'evaluation/result.json')
