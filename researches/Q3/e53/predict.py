"""Six measured source-only obs, 2 fixed interpolators × 4 original-coordinate expressions. Never imports original source reader."""
from pathlib import Path
import hashlib,json,subprocess,time,sys
import numpy as np
from scipy.interpolate import PchipInterpolator,CubicSpline
from scipy.spatial.transform import Rotation
D=Path(__file__).parent;ANGLES=((0,0,0),(25,-40,15),(-55,30,70),(15,75,-20))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main(arm):
    assert arm in ('A','B')
    subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());assert q['all_source_pass'];res=[]
    for n,s in q['sources'].items():
        for z in s['selected']:
            p=D/'private'/f'{n}-{z["owner"]}-observed.npz';assert sha(p)==z['six_observation_file_sha256'];r=np.load(p);obs=r['observed_C'];ids=r['observed_ids'];tt=r['query_t'];t=tt[ids];assert len(obs)==len(t)==6 and len(tt)==z['original_rows']
            ctr=obs.mean(0);out=[];st=time.process_time()
            for angles in ANGLES:
                R=Rotation.from_euler('xyz',angles,degrees=True).as_matrix();coords=(obs-ctr)@R.T
                f=PchipInterpolator(t,coords,axis=0) if arm=='A' else CubicSpline(t,coords,axis=0,bc_type='natural')
                pred=f(tt)@R+ctr;assert np.isfinite(pred).all();out.append(pred)
            pred=np.array(out);cpu=time.process_time()-st;assert pred.shape==(len(ANGLES),len(tt),3)
            obsmax=float(np.max(np.linalg.norm(pred[:,ids]-obs[None],axis=-1))*1000)
            w=D/'private'/f'{arm}-{n}-{z["owner"]}-predict.npz';np.savez_compressed(w,pred=pred,query_t=tt,observed_ids=ids)
            res.append({'source':n,'owner':z['owner'],'original_native_rows':len(tt),'observed_centroids':len(obs),'observed_anchor_max_mm':obsmax,'candidate_CPU_seconds_4_frames':cpu,'prediction_sha256':sha(w)})
    dump(D/f'candidate-{arm}.json',{'arm':arm,'scope':'Only six actual source observed centroid data and known row gauge. 4 rigid coordinate re-expressions, no dense author C access.','angles_xyz_degrees':ANGLES,'candidate_count':len(res),'rows':res,'actual_source_held_C_reads':0})
    print(arm,len(res),max(x['observed_anchor_max_mm']for x in res),sum(x['candidate_CPU_seconds_4_frames']for x in res),flush=True)
if __name__=='__main__':main(sys.argv[1])
