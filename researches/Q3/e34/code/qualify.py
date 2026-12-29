"""Development qualification: unsigned magnitudes only, no tangent angles or native truth."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from observation import parts,OWNERS
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
D=Path(sys.argv[1]);t=time.monotonic();rec=json.loads((D/'receipt.json').read_text());assert rec['split']=='qual'
rows=[];count={int(i):[] for i in OWNERS};vpool=[]
for i,v in enumerate(rec['views']):
 pf=D/f'v{i}-rgb.png';pm=D/f'v{i}-owners.png';assert sha(pf)==v['rgb_sha256'] and sha(pm)==v['mask_sha256'];rgb=np.array(Image.open(pf));owner=np.array(Image.open(pm));_,_,_,_,_,_,fields=parts(rgb,owner)
 row={'view':i,'yaw_pitch':v['yaw_pitch'],'owners':[]}
 for o,safe,d,ax,ay,a,b in fields:
  shared=int((a&b).sum());count[o].append(shared);row['owners'].append({'owner':o,'visible_px':int((owner==o).sum()),'safe_px':int(safe.sum()),'A_eligible_px':int(a.sum()),'B_eligible_px':int(b.sum()),'shared_eligible_px':shared})
 rows.append(row);vpool.append(sum(k['shared_eligible_px']for k in row['owners']))
print('per-owner source-only support',count)
g={'actual_five_original_unlit_materials_and_owner_counts':rec['source_original_unlit_materials']==5 and rec['selected_owner_T']=={'2':1330,'13':264,'14':264},'shared_support_ge800':sum(vpool)>=800,'each_owner_ge80':all(sum(a)>=80 for a in count.values()),'each_owner_two_dev20':all(sum(x>=20 for x in a)>=2 for a in count.values()),'three_dev_views40':sum(x>=40 for x in vpool)>=3}
out={'source_sha256':rec['source_sha256'],'capture_receipt_sha256':sha(D/'receipt.json'),'actual_native_scene_T':rec['actual_native_scene_T'],'source_only_unsigned_signal_qualification':True,'no_prediction_angles_or_native_truth_evaluated':True,'by_view':rows,'shared_count_per_owner':{str(o):sum(x)for o,x in count.items()},'shared_total':sum(vpool),'view_shared_counts':vpool,'gates':g,'qualified':all(g.values()),'qualification_seconds':time.monotonic()-t}
(D/'qualification.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
