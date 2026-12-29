from pathlib import Path
import json,hashlib
import numpy as np
from source import Camera,load,observe,IDS,sha
D=Path(__file__).resolve().parent;q=json.load(open(D/'qualification.json'));cfg=q['camera'];T=D/'train';T.mkdir(exist_ok=True);data,target,truth,ctx=load();rows=[]
for yaw in [180,135,90]:
 c=Camera(cfg['center_m'],cfg['span_m'],yaw,0,size=(cfg['size'],cfg['size']));v=observe(data,target,c)
 np.savez_compressed(T/f'view-{yaw}.npz',**v)
 row={'yaw':yaw,'available_brow':int(v['available_brow'].sum()),'potential_brow':int(v['potential_brow'].sum()),'source_visible_brow':int(v['source_visible_brow'].sum()),'target_blocks':int((v['potential_brow']&~v['source_visible_brow']).sum()),'owner_support':{str(i):int((v['source_owner']==i).sum())for i in IDS},'unknown_context_pixels':int((~v['known_owner']).sum())};rows.append(row);print(row,flush=True)
assert all(v['target_blocks']>=20 and v['source_visible_brow']>=20 for v in rows[:2]),'target-specific usable positive/negative brow support failed'
assert rows[2]['source_visible_brow']==0,'fixed 90° source occlusion mismatch'
(T/'packet.json').write_text(json.dumps({'source_sha256':q['source_sha256'],'camera':cfg,'views':rows,'ids':IDS,'source_policy':'actual near-opaque alpha-safe physical observer, not full MToon; oracle isolated source leaf masks, visible source owner and fixed carrier raster depth only. No target metric depths/positions in fit.','observation_file_sha256':{p.name:sha(p)for p in T.glob('*.npz')}},indent=2))
