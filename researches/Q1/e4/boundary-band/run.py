"""Replay the generated-only fit and separately frozen actual-source evaluation."""
from pathlib import Path
import argparse,json,hashlib,os,sys,shutil,subprocess,datetime
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('stage',choices=['fit','freeze','evaluate','figure'])
 p.add_argument('--output-dir',required=True,type=Path)
 p.add_argument('--image',type=Path,help='Exact recorded generated sheet; required only for fit.')
 p.add_argument('--source-dir',type=Path,help='External exact private actual source files; required only for evaluation or figure.')
 a=p.parse_args();out=a.output_dir.resolve()
 repo=next((q for q in HERE.parents if (q/'researches').is_dir() and (q/'base').is_dir()),None)
 if out==HERE or HERE in out.parents or (repo is not None and (out==repo or repo in out.parents)):
  p.error('Choose private external output directory')
 lin=json.loads((HERE/'source-lineage.json').read_text())
 generated=json.loads((HERE/'generation-receipt.json').read_text())
 filenames=['fit.py','boundary_band.py','local_axis.py','source_capture.py','evaluate.py','figure.py','confidence_core.py']
 if a.stage=='fit':
  if a.image is None or sha(a.image)!=generated['generated_sha256']:raise ValueError('Exact recorded generated input required')
  out.mkdir(parents=True,exist_ok=False);(out/'candidates').mkdir();(out/'evaluation').mkdir()
  for n in filenames:
   f=(HERE/lin[n]['shared_dependency']).resolve() if 'shared_dependency' in lin[n] else HERE/n
   expected=lin[n].get('portable_sha256',lin[n]['original_sha256'])
   if sha(f)!=expected:raise ValueError(f'Source identity mismatch: {n}')
   shutil.copyfile(f,out/n)
  for n in ['generation-receipt.json','source-preflight.json','protocol.md','original-prereg.sha256']:
   shutil.copyfile(HERE/n,out/n)
  shutil.copyfile(a.image,out/'generated-sheet.png')
  subprocess.run([sys.executable,'-B',str(out/'fit.py')],cwd=out,check=True)
 elif a.stage=='freeze':
  if list((out/'evaluation').iterdir()):raise ValueError('Evaluation already exists')
  if sha(out/'generated-sheet.png')!=generated['generated_sha256']:raise ValueError('Generated image changed')
  for n in filenames:
   if sha(out/n)!=lin[n].get('portable_sha256',lin[n]['original_sha256']):raise ValueError('Frozen source changed')
  r=json.loads((out/'candidates/fit-receipt.json').read_text())
  if set(r['arms'])!={'strict','uniform75','local75','band75'}:raise ValueError('Incomplete fit')
  for n,v in r['arms'].items():
   if sha(out/'candidates'/f'{n}.npz')!=v['sha256']:raise ValueError('Candidate changed')
  files=[out/n for n in filenames]+[out/n for n in ['generation-receipt.json','source-preflight.json','protocol.md','original-prereg.sha256']]+list((out/'candidates').iterdir())
  frozen={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'held_evaluation_empty':True,'generated_sha256':generated['generated_sha256'],'files':{str(f.relative_to(out)):sha(f) for f in files}}
  with (out/'candidate-freeze.json').open('x')as fp:json.dump(frozen,fp,indent=1)
 else:
  if a.source_dir is None:p.error('Explicit external source directory required')
  src=a.source_dir.resolve();s=json.loads((HERE/'source-preflight.json').read_text())['source']
  for n,k in [('private-geometry-arrays.json','source_geometry_sha256'),('private-component-receipt.json','source_component_sha256')]:
   if sha(src/n)!=s[k]:raise ValueError('Actual source identity mismatch')
  if a.stage=='evaluate' and list((out/'evaluation').iterdir()):raise ValueError('Evaluation already exists')
  env=dict(os.environ,ANIMAKER_BARBARA_SOURCE_DIR=str(src))
  subprocess.run([sys.executable,'-B',str(out/('evaluate.py' if a.stage=='evaluate' else 'figure.py'))],cwd=out,env=env,check=True)
if __name__=='__main__':main()
