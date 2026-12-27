"""Stage the original actual-model studies in an external private workspace."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys

HERE=Path(__file__).resolve().parent
STAGES={
 "e1-visible-hull":("visible_hull.py",[]),"e1-semantic-chart":("chart_hypothesis.py",[]),
 "e1-rgb":("rgb_track_fit.py",[]),"e1-dense":("dense_track_fit.py",[]),
 "e1-observability":("dense_track_observability.py",[]),"e1-curves":("semantic_curve_fit.py",[]),
 "e1-interior":("semantic_interior_fit.py",[]),
 "e2-visible-optics":("optical_visible_fit.py",[]),"e2-isolated-optics":("optical_isolated_fit.py",[]),
 "e2-crease-scene":("crease_fit.py",["scene"]),"e2-crease-isolated":("crease_fit.py",["isolated"]),
 "e2-optical-readback":("optical-plane-readback.py",[]),"e2-optical-edit":("optical-plane-edit-check.py",[]),
 "e2-crease-check":("crease-independent-geometry-check.py",[]),
 "e3-iris-outline":("iris_support_fit.py",[]),"e3-iris-markers":("iris_marker_fit.py",[]),
 "e3-iris-oracle-posthoc":("iris-posthoc-check.py",[]),"e3-multiaxis-fit":("wrapped_iris_train.py",[]),
 "e3-multiaxis-held":("wrapped_iris_held_eval.py",[]),
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('stage',choices=['check','init',*STAGES]);p.add_argument('--source-root',required=True,type=Path)
 p.add_argument('--repo-root',required=True,type=Path);p.add_argument('--work-dir',required=True,type=Path)
 p.add_argument('--held-receipt',type=Path,help='Explicit sealed multiaxis held receipt from the same authorized source')
 p.add_argument('--iris-freeze-sha256',help='Explicit newly frozen train checkpoint SHA; historical exact freeze is default')
 a=p.parse_args()
 root=a.source_root.resolve();repo=a.repo_root.resolve();work=a.work_dir.resolve()
 if work==repo or repo in work.parents: p.error('Private working output must be outside the repository')
 lin=json.loads((HERE/'source-lineage.json').read_text())
 for f,h in [('camera-and-source-receipt.json',lin['known_source_camera_receipt_sha256']),('dense_face_bare_chain/dense-camera-receipt.json',lin['dense_observation_receipt_sha256'])]:
  if sha(root/f)!=h:raise ValueError(f'Incorrect input receipt: {f}')
 for f,h in [('base/fit/rest_handles.py',lin['rest_handles_sha256']),('base/qa/strict_crossing_gate.py',lin['strict_crossing_gate_sha256'])]:
  if sha(repo/f)!=h:raise ValueError(f'Unexpected helper version: {f}')
 for f,info in lin['source'].items():
  q=HERE/(f if f=='vh_core.py' else 'scripts/'+f)
  if sha(q)!=info['portable_sha256']:raise ValueError(f'Source hash mismatch: {f}')
 if a.stage=='check':
  additional=json.loads((HERE/'external-input-receipts.json').read_text())
  for file,h in additional.items():
   if sha(root/file)!=h:raise ValueError(f'Incorrect external observation receipt: {file}')
  import numpy,scipy,cv2,vtk,PIL
  print('Confirmed source receipts and helper/source hashes; dependencies import:',numpy.__version__,scipy.__version__,cv2.__version__,vtk.vtkVersion.GetVTKVersion(),PIL.__version__)
  return
 dest=work/'hjt-private'
 if a.stage=='init':
  work.mkdir(parents=True,exist_ok=False);dest.mkdir()
  shutil.copyfile(HERE/'vh_core.py',work/'vh_core.py')
  for q in (HERE/'scripts').glob('*.py'):shutil.copyfile(q,dest/q.name)
  return
 for f,info in lin['source'].items():
  q=work/'vh_core.py' if f=='vh_core.py' else dest/f
  if sha(q)!=info['portable_sha256']:raise ValueError(f'Working code changed: {f}')
 script,args=STAGES[a.stage];args=list(args)
 env=dict(os.environ,ANIMAKER_Q2_TRUTH=str(root),ANIMAKER_Q2_REPO=str(repo))
 if a.iris_freeze_sha256:
  actual=sha(dest/'iris-multiaxis-joint-frozen.json')
  if actual!=a.iris_freeze_sha256:raise ValueError('Unverified fresh iris checkpoint')
  env['ANIMAKER_Q2_IRIS_FREEZE']=actual
 if a.stage=='e3-multiaxis-held':
  if a.held_receipt is None:p.error('Explicit held receipt required')
  args.append(str(a.held_receipt.resolve()))
 subprocess.run([sys.executable,'-B',str(dest/script),*args],cwd=dest,env=env,check=True)
if __name__=='__main__':main()
