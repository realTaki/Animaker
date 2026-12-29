"""Replay exact saved local predictor outputs and actual native qualification without new inference. Original model is not distributed."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil,numpy as np
from PIL import Image
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--e16-replay',type=Path,required=True);p.add_argument('--e13-replay',type=Path,required=True);p.add_argument('--C-replay',type=Path,required=True);p.add_argument('--C-report',type=Path,required=True);p.add_argument('--raw-inference',type=Path,required=True);p.add_argument('--girl-vrm',type=Path,required=True);p.add_argument('--akane-patch',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();E=a.e16_replay.resolve(strict=True);E13=a.e13_replay.resolve(strict=True);C=a.C_replay.resolve(strict=True);IR=a.raw_inference.resolve(strict=True);assert sha(E13/'result.json')==l['e13_source_result_sha256'];assert sha(E/'train/camera.json')==l['e16_original_camera_sha256'] and sha(E/'train/A-mask-ids.npz')==l['e16_original_mask_sha256']and sha(E/'train/B-visible-depth.npz')==l['e16_original_depth_sha256'];assert sha(C/'qualification/qualification.json')==l['C_actual_result_sha256'] and sha(IR/'inference-receipt.json')==l['inference_receipt_sha256'];assert sha(H/'official-wheels-receipt.json')==l['official_wheels_receipt_sha256']
for n,h in l['inference_outputs_sha256'].items():
 p=IR/n;assert sha(p)==h;z=np.load(p,allow_pickle=False);raw=z['raw'];assert raw.dtype==np.float32 and raw.shape==(518,518) and np.array_equal(np.asarray(Image.fromarray(raw).resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32),z['relative_depth'])
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('prepare.py','qualify.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_E16_REPLAY':str(E),'ANIMAKE_E13_REPLAY':str(E13),'ANIMAKE_C_REPLAY':str(C),'ANIMAKE_C_REPORT':str(a.C_report.resolve(strict=True)),'ANIMAKE_GIRLA_VRM':str(a.girl_vrm.resolve(strict=True)),'ANIMAKE_AKANE_PATCH':str(a.akane_patch.resolve(strict=True)),'ANIMAKE_REPO':str(a.repo.resolve(strict=True)),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
subprocess.run([sys.executable,'prepare.py'],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
(O/'inference').symlink_to(IR,target_is_directory=True)
subprocess.run([sys.executable,'qualify.py'],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,h in l['exact_files'].items():assert sha(O/n)==h,(n,sha(O/n),h)
assert not json.loads((O/'qualification/result.json').read_text())['admitted']
print('PASS six exact saved raw predictor outputs and independent raw→128 conversion, 15 exact source safe/gauged depth/score/figure files. No new inference or D fit.')
