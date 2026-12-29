"""Replay frozen source optimization from verified locally acquired CC0 inputs.
No source downloads, archive extraction of unrelated data or outputs inside the repository.
The default reader notebook does not rerun fitting; --check-only verifies source locks.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
HERE=Path(__file__).resolve().parent
LINE=json.loads((HERE/'receipts/source-lineage.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def verify(p,h):
 if sha(p)!=h:raise ValueError('SHA256 differs: '+p.name)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--inputs',type=Path,required=True,help='Local folder containing exact acquired archives in source-lineage.json')
 p.add_argument('--repo',type=Path,required=True,help='Repository with pinned Q2/e18 parser, base/qa and existing node_modules')
 p.add_argument('--out',type=Path,help='Fresh private output outside repository')
 p.add_argument('--arm',choices=['body','head','all'],default='all')
 p.add_argument('--check-only',action='store_true')
 a=p.parse_args();R=a.repo.resolve();inputs=a.inputs.resolve()
 for n,meta in LINE['source_archive_inputs'].items():
  f=inputs/n
  if f.stat().st_size!=meta['bytes']:raise ValueError('Input size differs: '+n)
  verify(f,meta['sha256'])
 helpers=R/'researches/Q2/e18/code'
 for n,h in LINE['reusable_Q2e18_parser_sha256'].items():verify(helpers/n,h)
 for n,h in LINE['shared_helpers_sha256'].items():verify(R/n,h)
 for n,v in LINE['lineage'].items():verify(HERE/n,v['archived_sha256'])
 print('Original input archives, exact source-safe handoff files and helper locks verified.')
 if a.check_only:return
 if not a.out:raise ValueError('Require --out for private replay')
 out=a.out.resolve()
 if out==R or R in out.parents or out.exists():raise ValueError('Fresh output must be outside repository')
 out.mkdir(mode=0o700)
 def run(*args,cwd,env):subprocess.run([str(x)for x in args],cwd=cwd,env=env,check=True)
 for arm in ['body','head']:
  if a.arm not in ('all',arm):continue
  d=out/arm;d.mkdir();(d/'private').mkdir(mode=0o700)
  for n in LINE['source_archive_inputs']:(d/'private'/n).symlink_to(inputs/n)
  for f in (HERE/'code'/arm).iterdir():
   if f.is_file():shutil.copyfile(f,d/f.name)
  env=os.environ|{'ANIMAKE_DONOR_WORK':str(d),'ANIMAKE_FBX_HELPERS':str(helpers),'ANIMAKE_REPO_ROOT':str(R)}
  env['PYTHONPATH']=str(helpers)+(os.pathsep+env['PYTHONPATH']if env.get('PYTHONPATH')else '')
  def py(n,*x):run(sys.executable,d/n,*x,cwd=d,env=env)
  if arm=='body':
   for n in ['source.py','reduce.py','export.py']:py(n)
   expected=json.loads((HERE/'receipts/body/export-receipt.json').read_text())
   for v in expected:verify(d/(v['name']+'.glb'),v['GLB_sha256'])
   py('evaluate-validation.py',R);py('contact_identity.py',R);py('detail.py',R)
   # Stock-capture originals are on the archived actual raster; separate optional viewer below.
   print('Native body replay/export hashes passed; fixed CPU score/render and source-face pair audit completed.')
  else:
   py('opt_head.py','Akane','Sick');py('export_fbx.py')
   h=json.loads((HERE/'receipts/head/native-export-receipt.json').read_text())
   verify(d/'Akane-PC-original-exact.fbx',h['sourceSHA']);verify(d/'Akane-PC-affine-opt.fbx',h['nativeCandidateSHA'])
   run('node',d/'native-readback.mjs',cwd=d,env=env);py('visual_validate.py')
   print('Native head exact export hashes passed; ordinary FBXLoader geometry check and actual fixed raster completed.')
if __name__=='__main__':main()
