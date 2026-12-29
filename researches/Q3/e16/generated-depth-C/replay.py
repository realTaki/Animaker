"""Replay saved actual generated depth/map and fixed ordinal diagnostic. No generator call or conditional C fit."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--e16-replay',type=Path,required=True);p.add_argument('--e13-replay',type=Path,required=True);p.add_argument('--girl-vrm',type=Path,required=True);p.add_argument('--akane-patch',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();E=a.e16_replay.resolve(strict=True);E13=a.e13_replay.resolve(strict=True);assert sha(E/'train/camera.json')==l['original_e16_camera_sha256'] and sha(E/'train/B-visible-depth.npz')==l['original_B_native_depth_sha256'] and sha(E/'train/A-mask-ids.npz')==l['original_A_mask_ids_sha256'];assert sha(E13/'result.json')==l['original_source_audit_sha256'];assert sha(H/'ai-depth-sheet.png')==l['actual_generated_depth_sha256'] and sha(H/'imagegen-receipt.json')==l['imagegen_receipt_sha256']
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('qualify.py','ordinal.py','serialize_driver.py','native-train-sheet.png'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_E16_REPLAY':str(E),'ANIMAKE_E13_REPLAY':str(E13),'ANIMAKE_GIRLA_VRM':str(a.girl_vrm.resolve(strict=True)),'ANIMAKE_AKANE_PATCH':str(a.akane_patch.resolve(strict=True)),'ANIMAKE_REPO':str(a.repo.resolve(strict=True)),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
for script,out in [('serialize_driver.py','qualification'),('ordinal.py','ordinal-eval')]:subprocess.run([sys.executable,script,'--image',str(H/'ai-depth-sheet.png'),'--out',out],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,h in l['exact_artifacts'].items():assert sha(O/n)==h,(n,sha(O/n),h)
assert not json.loads((O/'qualification/qualification.json').read_text())['admitted']
print('PASS five exact generated-depth qualification, candidate observation packet, support, visual error and ordinal report bytes; no C geometry authorized.')
