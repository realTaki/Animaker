import json, hashlib, numpy as np
from pathlib import Path
source_dir=Path(__import__('os').environ['ANIMAKER_LUMINE_TRUTH']).resolve()
exec((source_dir/'render_hjt_head.py').read_text().split("contact('actual-isolation.jpg'",1)[0])
prot=json.load(open('protocol.json'));new=out/'new_held_eval_only';new.mkdir(exist_ok=True)
receipt={}
for part,i in [('side_lock_1',7),('side_lock_2',8)]:
 d=new/part;d.mkdir(exist_ok=True);rows=[]
 for k,(a,e) in enumerate(prot['new_held_views']):
  im,z,tid,ll,c=render([i],a,e);np.savez_compressed(d/f'{k:02d}.npz',depth=z,mask=np.isfinite(z));c['file']=f'{k:02d}.npz';rows.append(c)
 receipt[part]=rows
(new/'camera-receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
print('sealed new held',sha(new/'camera-receipt.json'),flush=True)
