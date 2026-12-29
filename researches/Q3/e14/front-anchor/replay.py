"""Replay anchored actual result using verified previous e14 source replay and archived A report. No ImageGen calls."""
from pathlib import Path
import argparse,hashlib,os,sys,json,subprocess,shutil
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();l=json.loads((H/'source-lineage.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--e14-replay',type=Path,required=True);p.add_argument('--e14-report',type=Path,default=H.parent);p.add_argument('--out',type=Path,required=True);a=p.parse_args();E=a.e14_replay.resolve(strict=True);R=a.e14_report.resolve(strict=True);assert sha(R/'qualification.json')==l['original_A_result_sha256'] and sha(R/'ai-color-sheet.png')==l['original_A_image_sha256'];assert sha(E/'camera.json')==l['original_A_camera_sha256']
assert sha(H/'ai-anchor-sheet.png')==l['output_sha256'] and sha(H/'imagegen-receipt.json')==l['imagegen_receipt_sha256']
O=a.out.resolve();assert not O.exists();O.mkdir(mode=0o700)
for n in ('prepare.py','compare.py'):shutil.copyfile(H/n,O/n)
env={**os.environ,'ANIMAKE_E14_REPLAY':str(E),'ANIMAKE_E14_REPORT':str(R),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
subprocess.run([sys.executable,'prepare.py'],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,k in [('native-front-anchor.png','input_sha256'),('prompt.txt','prompt_sha256'),('source.json','source_sha256')]:assert sha(O/n)==l[k]
subprocess.run([sys.executable,'compare.py','--image',str(H/'ai-anchor-sheet.png'),'--out','comparison'],env=env,cwd=O,check=True,stdout=subprocess.DEVNULL)
for n,k in [('comparison.json','exact_result_sha256'),('actual-anchor-comparison.jpg','exact_comparison_board_sha256'),('parsed-labels.npz','exact_parsed_labels_sha256')]:assert sha(O/'comparison'/n)==l[k],(n,sha(O/'comparison'/n),l[k])
print('PASS exact front-only source anchor, prompt, source receipt, actual unknown-five comparator, parsed labels and actual comparison (6/6 bytes).')
