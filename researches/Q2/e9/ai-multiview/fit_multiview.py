"""Two new actual generated obliques; retain the already frozen front exactly."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE/'ai-stage'))
from fit_predicted import alignment
from fit import CFG,sha,dump,load_observations,intervals,integrate
def main():
    p=argparse.ArgumentParser();p.add_argument('--positive',required=True,type=Path);p.add_argument('--negative',required=True,type=Path);p.add_argument('--front-frozen',required=True,type=Path);p.add_argument('--observations',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    t=time.perf_counter();a.output.mkdir(parents=True,exist_ok=False);obs=load_observations(a.observations)
    fr=json.loads((a.front_frozen/'freeze.json').read_text());assert fr['eligible'];assert sha(a.front_frozen/'E-predicted-split-00.npz')==fr['candidate']['sha256']=='d6641f99ccccb5520dae190e15fa2556642648d09fd26a3e5dec53b024d267cb'
    assert sha(a.front_frozen/'registered-prediction.npz')==fr['registered_sha256'];rows=[]
    for ix,path in enumerate([a.positive,a.negative],1):
        cam,o=obs[ix];assert cam['yaw_deg']==(45 if ix==1 else -45)
        start=time.perf_counter();img=Image.open(path);w,h=img.size;eligibility=min(w,h)/max(w,h)>=.99 and img.mode in ('RGB','RGBA','P') and img.format=='PNG'
        rec=dict(view=ix, camera=cam,generated_sha256=sha(path),generated_size=[w,h],generated_format=img.format,generated_mode=img.mode,aspect_eligible=bool(eligibility))
        if not eligibility:
            rec.update(eligible=False,reason='aspect/mode/format');rows.append(rec);continue
        rgb=np.asarray(img.convert('RGB').resize((cam['size'],cam['size']),Image.Resampling.BILINEAR)).astype(float)
        N,valid,fg,align=alignment(rgb,o['mask']);rp=a.output/f'registered-{ix:02d}.npz';np.savez_compressed(rp,normal=N,valid=valid,mask=fg)
        eligibility=align['selected_actual_iou']>=.90 and align['valid_fraction']>=.90
        rec.update(eligible=bool(eligibility),alignment=align,registered_sha256=sha(rp),registered_name=rp.name)
        if eligibility:
            Y,X,lo,hi,ntotal=intervals(obs,ix);mask=np.zeros(o['mask'].shape,bool);mask[Y,X]=True
            z,c,info=integrate(mask,N,o['labels'],Y,X,lo,hi,True);d=np.full(mask.shape,np.nan,np.float32);d[Y,X]=z/cam['scale'];group=np.full(mask.shape,-1,np.int32);group[Y,X]=c
            f=a.output/f'E-predicted-split-{ix:02d}.npz';np.savez_compressed(f,depth_m=d,component=group,valid=mask)
            v=np.maximum(lo-z,0)+np.maximum(z-hi,0)
            info.update(hull_violation_rate=float((v>1e-6).mean()),hull_violation_mean_mm=float(v.mean()/cam['scale']*1e3),sha256=sha(f),name=f.name,common_hull_pixels=len(Y))
            rec['candidate']=info
        else:rec['reason']='fixed mask IoU or valid-prediction coverage gate'
        rec['elapsed_s']=time.perf_counter()-start;rows.append(rec)
    dump(a.output/'freeze.json',dict(front_freeze_sha256=sha(a.front_frozen/'freeze.json'),front_candidate_sha256=fr['candidate']['sha256'],input_observation_manifest_sha256=sha(a.observations/'cameras.json'),rows=rows,eligible=all(r['eligible'] for r in rows),total_s=time.perf_counter()-t))
    print(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':main()
