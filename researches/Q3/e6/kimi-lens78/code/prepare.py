from pathlib import Path
import os
import json
import numpy as np
from source import Camera,load,observe,sha
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_KIMI_PRIVATE_RUN']).resolve();Q=Path(os.environ['ANIMAKE_KIMI_PRIVATE_QUALIFICATION']).resolve();q=json.load(open(PRE/'train/packet.json'));cfg=q['camera'];T=D/'train';T.mkdir(exist_ok=True);data,target,raw,ctx=load();assert set(raw)=={78} and 'h17:76' in ctx
rows=[]
for yaw in [180,135,90,112.5]:
 tag=str(yaw);c=Camera(cfg['center_m'],cfg['span_m'],yaw,0,size=(cfg['size'],cfg['size']));v=observe(data,target,c);prior=np.load(PRE/'train'/f'view-{yaw}.npz')if yaw!=112.5 else np.load(Q/'private-fourth-observation.npz');assert np.array_equal(v['isolated78'],prior['isolated78'])
 np.savez_compressed(T/f'view-{tag}.npz',**v);row={'yaw':yaw,'available_brow':int(v['available_brow'].sum()),'potential_brow':int(v['potential_brow'].sum()),'source_visible_brow':int(v['source_visible_brow'].sum()),'target_blocks':int((v['potential_brow']&~v['source_visible_brow']).sum()),'owner_px':int((v['source_owner']==78).sum())};rows.append(row);print(row)
assert all(x['source_visible_brow']>=20 and x['target_blocks']>=10 for x in rows[:2]);assert rows[2]['source_visible_brow']==0
(T/'packet.json').write_text(json.dumps({'source_sha256':q['source_sha256'],'camera':cfg,'ids':[78],'source_policy':'same actual four view oracle isolated target masks exact bit readback; physical nearopaque fixed context including actual source leaf76; no target true 3D input. Fourth acquisition from preceding locked source-only qualification, no further source view acquisition.','views':rows,'old_packet_sha256':sha(PRE/'train/packet.json'),'source_only_qualifier_sha256':sha(Q/'qualification-result.json'),'observation_file_sha256':{p.name:sha(p)for p in T.glob('*.npz')}},indent=2))
