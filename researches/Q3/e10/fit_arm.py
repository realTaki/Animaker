"""Frozen e5 arm4 same policy for each input arm. Never reads truth/held files."""
from pathlib import Path
import argparse,sys,json,time,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'frozen'))
from compositional_hair import fit_hair_arm_v3,export_grouped_obj
p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cfg=json.loads(a.config.read_text());m=np.load(a.packet,allow_pickle=False)['mask128'];assert m.shape==(6,128,128) and m.dtype==bool and np.all(m.sum((1,2))>0)
assert cfg['fit_arm']=='arm4_multi_primitive' and cfg['fit_yaws']==[0,45,90,-45,-90,180] and cfg['max_tris_budget']==1680
assert not a.out.exists();a.out.mkdir(mode=0o700)
start=time.perf_counter();res=fit_hair_arm_v3(m,cfg['fit_yaws'],np.array(cfg['target_m']),cfg['fit_scale_px_per_m'],size=cfg['fit_size'],arm=cfg['fit_arm'],max_tris_budget=cfg['max_tris_budget'],max_layer2_parts=cfg['max_layer2_parts'],hole_weight=cfg['hole_weight']);elapsed=time.perf_counter()-start
tris=res['tris_xyz'];assert len(tris)==res['n_tris'] and len(tris)<=1680 and np.isfinite(tris).all()
np.save(a.out/'reconstruction.npy',tris,allow_pickle=False)
export_grouped_obj(res,str(a.out/'reconstruction.obj'))
keys=['arm','n_tris','shell_tris','nape_tris','n_active_masses','n_active_locks','n_controls','fit_iou','fit_hole_fill','fit_loss','crown_separated_top','crown_separated_bot','eval_calls','runtime_sec','shell_params','mass_params','lock_params']
receipt={k:res[k] for k in keys};receipt.update(packet_sha256=sha(a.packet),config_sha256=sha(a.config),actual_solver_sha256=sha(HERE/'frozen'/'compositional_hair.py'),mesh_sha256=sha(a.out/'reconstruction.npy'),obj_sha256=sha(a.out/'reconstruction.obj'),isolated_solver_wall_seconds=elapsed)
(a.out/'fit-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')
print('complete',a.out,json.dumps({k:receipt[k] for k in ['n_tris','n_controls','eval_calls','runtime_sec','fit_iou','mesh_sha256']}),flush=True)
