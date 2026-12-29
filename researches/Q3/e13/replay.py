"""Reproduce exact actual-source audit from separately obtained licensed source files."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();lineage=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--girl-vrm',type=Path,required=True);p.add_argument('--akane-patch',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert sha(a.girl_vrm)==lineage['source_sha256']['GirlA VRM'] and sha(a.akane_patch)==lineage['source_sha256']['Akane patch zip']
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700);(O/'frozen').mkdir()
for n,h in lineage['base_qa_frozen'].items():
 r=subprocess.check_output(['git','show',lineage['reference_git_commit']+':base/qa/'+n],cwd=a.repo);assert hashlib.sha256(r).hexdigest()==h;(O/'frozen'/n).write_bytes(r)
for n in ('audit.py','fine.py','inspect_fbx.py','donor_probe.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_REPO':str(a.repo.resolve()),'ANIMAKE_GIRLA_VRM':str(a.girl_vrm.resolve()),'ANIMAKE_AKANE_PATCH':str(a.akane_patch.resolve()),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
for n in ('audit.py','fine.py'):subprocess.run([sys.executable,n],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,h in lineage['exact_artifacts'].items():assert sha(O/n)==h,(n,sha(O/n),h)
print('PASS exact source geometry audit, native rail/lock mappings, both actual figures (4/4 byte identical).')
