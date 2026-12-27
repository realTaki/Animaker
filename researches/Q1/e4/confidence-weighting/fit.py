from pathlib import Path
import json,hashlib,time
import numpy as np
from prepare import SETS,generated_training
from confidence_core import assess,votes
from configuration import run_directory
D=run_directory()

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    report={}
    for name,cfg in SETS.items():
        t=time.perf_counter()
        masks,reg=generated_training(cfg)
        rows=assess(masks,cfg['yaws'])
        q=np.array([r['quality'] for r in rows]);w=np.array([r['weight'] for r in rows])
        reject=int(np.argmin(q[1:]))+1
        rweight=np.ones(len(q));rweight[reject]=0
        arm_weights={'strict':np.ones(len(q)),'uniform75':np.ones(len(q)),'confidence75':w,'reject75':rweight}
        result={'source_sha256':sha(cfg['path']),'fit_panels':cfg['panels'],'generated_registration':reg,
                'camera_quality':rows,'rejected_panel':cfg['panels'][reject],'train_pixel_counts':[int(m.sum()) for m in masks], 'arms':{}}
        for pose in ['nominal','estimated']:
            angles=cfg['yaws'] if pose=='nominal' else [r['estimated_yaw'] for r in rows]
            dx=[0]*len(q) if pose=='nominal' else [r['dx'] for r in rows]
            for arm,aw in arm_weights.items():
                start=time.perf_counter()
                occ=votes(masks,angles,dx,aw,threshold=1 if arm=='strict' else .75)
                fn=D/'candidates'/f'{name}-{pose}-{arm}.npz'
                np.savez_compressed(fn,occupancy=occ)
                result['arms'][pose+'-'+arm]={'weights':aw.tolist(),'train_angles':angles,'train_dx':dx,
                     'effective_views':int((aw>0).sum()),'effective_weight_count':float(aw.sum()**2/(aw@aw)),
                     'voxels':int(occ.sum()),'candidate_sha256':sha(fn),'fit_sec':time.perf_counter()-start}
        result['elapsed_sec']=time.perf_counter()-t;report[name]=result
    (D/'candidates'/'fit-receipt.json').write_text(json.dumps(report,indent=1,allow_nan=False))
if __name__=='__main__':main()
