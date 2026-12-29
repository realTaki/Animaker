"""Reproduce native training/held labels and exact saved AI qualification; no model or ImageGen call."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--e13-replay',type=Path,required=True);p.add_argument('--girl-vrm',type=Path,required=True);p.add_argument('--akane-patch',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();E=a.e13_replay.resolve(strict=True);assert sha(E/'result.json')==l['prior_e13_result_sha256'] and sha(E/'fine-result.json')==l['prior_e13_fine_result_sha256']
assert sha(H/'ai-color-sheet.png')==l['ai_result_sha256'] and sha(H/'imagegen-receipt.json')==l['actual_imagegen_receipt_sha256']
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('prepare.py','qualify.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_REPO':str(a.repo.resolve(strict=True)),'ANIMAKE_E13_REPLAY':str(E),'ANIMAKE_GIRLA_VRM':str(a.girl_vrm.resolve(strict=True)),'ANIMAKE_AKANE_PATCH':str(a.akane_patch.resolve(strict=True)),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
subprocess.run([sys.executable,'prepare.py'],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
assert sha(O/'camera.json')==l['camera_sha256'] and sha(O/'native-train-sheet.png')==l['native_train_sha256'] and sha(O/'private/native-visible-truth.npz')==l['private_truth_sha256']
subprocess.run([sys.executable,'qualify.py','--image',str(H/'ai-color-sheet.png'),'--out','qualification'],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,k in [('qualification.json','result_sha256'),('actual-comparison.jpg','comparison_sha256'),('fixed-parsed-labels.npz','parsed_labels_sha256')]:assert sha(O/'qualification'/n)==l[k],(n,sha(O/'qualification'/n),l[k])
print('PASS exact six native source/held camera truth, generated image identity, fixed qualification, parsed labels, actual comparison (6/6 bytes).')
