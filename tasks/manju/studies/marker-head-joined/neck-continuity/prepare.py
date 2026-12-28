"""Logical split: only exact original train masks/camera coordinates enter fitter."""
from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args();S=a.source;assert sha(S/'acquisition.npz')==CFG['acquisition_sha256']and sha(S/'preflight.json')==CFG['source_preflight_sha256']
with np.load(S/'acquisition.npz')as A:
 ids={int(i):k for k,i in enumerate(A['frames'])};train=np.asarray(CFG['train'],int);assert not set(train)&set(CFG['held'])and A['trust'][train].all();M=np.stack([A['mask'][ids[k],CFG['top']:]for k in train]);yaw=A['yaw'][train];c=CFG['fixed_cameras'];slide=-(c['axis']+c['rigid_x_offset_px']*np.cos(np.radians(yaw)))
 f=D/'train-only.npz';assert not f.exists();np.savez_compressed(f,frame=train,masks=M,yaws=yaw,slides=slide)
 r={'source_acquisition_sha256':CFG['acquisition_sha256'],'train_only_sha256':sha(f),'frame_ids':train.tolist(),'mask_array_sha256':arr_hash(M),'yaws_sha256':arr_hash(yaw),'slides_sha256':arr_hash(slide),'scope':'Uses only recorded train slices; original acquisition remains intact and held rows excluded entirely from candidate file.'};(D/'train-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
