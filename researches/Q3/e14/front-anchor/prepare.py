from pathlib import Path
import sys,hashlib,json,os
import numpy as np
from PIL import Image
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E14_REPLAY']).resolve(strict=True);REP=Path(os.environ['ANIMAKE_E14_REPORT']).resolve(strict=True);sys.path.insert(0,str(E));import qualify as base
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cam=json.loads((E/'camera.json').read_text());assert sha(E/'native-train-sheet.png')==cam['native_train_sheet_sha256'] and sha(E/'private/native-visible-truth.npz')==cam['private_truth_sha256']
T=np.load(E/'private/native-visible-truth.npz',allow_pickle=False)['train'];S=np.array(Image.open(E/'native-train-sheet.png').convert('RGB'));A=S.copy();colors=np.array([[255,255,255],*base.PAL.tolist(),base.GRAY.tolist(),[35,35,35]],np.uint8);m=T[0]>0;A[:512,:512][m]=colors[T[0][m]]
assert np.array_equal(A[:512,512:],S[:512,512:]) and np.array_equal(A[512:,:,:],S[512:,:,:]);assert np.array_equal(A[:512,:512][~m],S[:512,:512][~m])
Image.fromarray(A).save(H/'native-front-anchor.png',optimize=True)
# Verify image pixels byte-exact (no compression relabeling); only actual front hair changes.
R=np.array(Image.open(H/'native-front-anchor.png').convert('RGB'));assert np.array_equal(A,R);assert np.array_equal(R[:512,:512][m],colors[T[0][m]])
old=(REP/'prompt.txt').read_text();new=old.replace('Recolor the hair in this exact six-panel technical turntable.','Recolor the hair in this exact six-panel technical turntable. The FRONT 0° panel ALREADY contains the exact flat seven-color identity anchor; preserve it pixel-for-pixel and use those exact existing visible colors to track the same physical locks in the other five gray panels. Do not treat a lock hidden by the gray exterior as visible. Only recolor the remaining five gray view panels.');assert new!=old;(H/'prompt.txt').write_text(new)
rec={'schema':'Q3-e14-front-anchor-source-v1','original_cam_sha256':sha(E/'camera.json'),'original_native_sha256':sha(E/'native-train-sheet.png'),'previous_ai_sha256':sha(REP/'ai-color-sheet.png'),'previous_result_sha256':sha(REP/'qualification.json'),'original_prompt_sha256':sha(REP/'prompt.txt'),'original_qualifier_sha256':sha(E/'qualify.py'),'oracle_front_anchor_only':True,'actual_front_changed_pixel_count':int(np.any(A!=S,-1).sum()),'unchanged_other_five_pixels':int(5*512*512),'unchanged_other_five_pixel_sha256':hashlib.sha256(np.concatenate([S[i//3*512:(i//3+1)*512,i%3*512:(i%3+1)*512] for i in range(1,6)]).tobytes()).hexdigest(),'input_sha256':sha(H/'native-front-anchor.png'),'prompt_sha256':sha(H/'prompt.txt')};(H/'source.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n');print(json.dumps(rec,indent=2))
