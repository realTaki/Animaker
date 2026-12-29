"""Exact source-free saved-depth correspondence and abstention replay, no native depth or model calls."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--D-replay',type=Path,required=True);p.add_argument('--e16-replay',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();D=a.D_replay.resolve(strict=True);E=a.e16_replay.resolve(strict=True);assert sha(E/'train/camera.json')==l['original_E16_camera_sha256'];assert sha(D/'prepared/safe-visible-mask.npz')==l['original_D_safe_visible_mask_sha256']and sha(D/'prepared/receipt.json')==l['original_D_safe_source_receipt_sha256'];assert sha(D/'inference/inference-receipt.json')==l['original_D_inference_receipt_sha256'];assert sha(D/'qualification/silhouette-gauge.json')==l['original_A_D_silhouette_gauge_sha256']and sha(D/'qualification/A-safe-support.npz')==l['original_A_source_free_safe_support_sha256']
for n,h in l['D_inferred_view_arrays_sha256'].items():assert sha(D/'inference'/n)==h
for i,h in enumerate(l['D_input_view_raster_sha256'],1):assert sha(D/'prepared'/f'rgb-{i}.png')==h
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('tracks.py','align.py','display_caption.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_D_REPLAY':str(D),'ANIMAKE_E16_REPLAY':str(E),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
for n in ('tracks.py','align.py','display_caption.py'):subprocess.run([sys.executable,n],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,h in l['exact_actual_artifacts'].items():assert sha(O/n)==h,(n,sha(O/n),h)
z=json.loads((O/'alignment/alignment-receipt.json').read_text());assert not z['B_gauge_fit_executed'] and not z['native_truth_depth_read']
print('PASS five exact source-free correspondence/array/board/caption/abstention artifacts; no gauge fit, native metric scoring, or model call.')
