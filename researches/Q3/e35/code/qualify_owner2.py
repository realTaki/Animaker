import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from observation import parts
from camera_roster import QUAL,HELD
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
D=Path(sys.argv[1]);t=time.monotonic();rec=json.loads((D/'receipt.json').read_text());assert rec['split']=='qual' and [tuple(v['yaw_pitch'])for v in rec['views']]==list(QUAL)
rows=[];shared=[]
for i,v in enumerate(rec['views']):
 pf=D/f'v{i}-rgb.png';pm=D/f'v{i}-owners.png';assert sha(pf)==v['rgb_sha256'] and sha(pm)==v['mask_sha256'];rgb=np.array(Image.open(pf));owner=np.array(Image.open(pm));_,_,_,_,_,_,fields=parts(rgb,owner)
 o,safe,d,ax,ay,a,b=next(x for x in fields if x[0]==2)
 n=int((a&b).sum());shared.append(n);rows.append({'view':i,'yaw_pitch':v['yaw_pitch'],'visible_px':int((owner==2).sum()),'safe_px':int(safe.sum()),'A_eligible_px':int(a.sum()),'B_eligible_px':int(b.sum()),'shared_eligible_px':n})
g={'actual_five_original_unlit_materials_and_owner2_count':rec['source_original_unlit_materials']==5 and rec['actual_native_scene_T']==48135 and rec['selected_owner_T']['2']==1330,'shared_support_ge800':sum(shared)>=800,'owner2_shared_ge80':sum(shared)>=80,'atleast_two_dev20':sum(x>=20 for x in shared)>=2,'atleast_three_new_dev40':sum(x>=40 for x in shared)>=3}
out={'source_sha256':rec['source_sha256'],'capture_receipt_sha256':sha(D/'receipt.json'),'actual_native_scene_T':rec['actual_native_scene_T'],'source_single_owner':2,'source_only_unsigned_signal_qualification':True,'no_prediction_angles_or_native_truth_evaluated':True,'by_view':rows,'shared_total':sum(shared),'view_shared_counts':shared,'gates':g,'qualified':all(g.values()),'qualification_seconds':time.monotonic()-t}
(D/'qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
