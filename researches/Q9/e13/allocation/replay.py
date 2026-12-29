"""Source-only matched allocation replay from an exact, locally produced prior PC budget study.
Default check-only does not generate geometry. Actual models remain in a fresh external workdir.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
HERE=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def check(p,h):
 if sha(p)!=h:raise ValueError('digest differs: '+p.name)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--repo',type=Path,required=True);p.add_argument('--original-body-work',type=Path,required=True)
 p.add_argument('--out',type=Path);p.add_argument('--check-only',action='store_true')
 a=p.parse_args();R=a.repo.resolve();O=a.original_body_work.resolve();B=R/'researches/Q9/e13'
 lineage=json.loads((HERE/'receipts/source-lineage.json').read_text())
 for n,v in lineage['archived'].items():check(HERE/n,v['archive_sha256'])
 for n,v in lineage['original_handoff_existing_identical_paths'].items():check(B/v['existing_e13_path'],v['sha256'])
 for line in (HERE/'receipts/dependency.sha256').read_text().splitlines():
  h,n=line.split(maxsplit=1);check(O/n,h)
 print('All exact prior native body dependency and archive lineage locks verified.')
 if a.check_only:return
 if not a.out:raise ValueError('Require fresh private --out outside repository')
 d=a.out.resolve()
 if R==d or R in d.parents or d.exists():raise ValueError('Fresh output outside repo required')
 d.mkdir(mode=0o700)
 for f in (HERE/'code').iterdir():
  if f.is_file():shutil.copyfile(f,d/f.name)
 for file in ['raster.cpp','stock.mjs']:shutil.copyfile(B/'code/body'/file,d/file)
 env=os.environ|{'OPENBLAS_NUM_THREADS':'1'}
 for n,args in [('policy.py',[O]),('export-c.py',[O])]:subprocess.run([sys.executable,str(d/n),*map(str,args)],cwd=d,env=env,check=True)
 check(d/'C-12126.glb',lineage['candidate_native_SHA256'])
 subprocess.run([sys.executable,str(d/'evaluator.py'),str(R),str(O)],cwd=d,env=env,check=True)
 print('Exact C native GLB and original fixed scientific evaluation complete. Optional stock/board capture uses actual copied stock.mjs and author recipe; no network or user browser assumed.')
if __name__=='__main__':main()
