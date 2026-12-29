"""Given original dense major chords and six observed ratios; source-free predictor."""
from pathlib import Path
import hashlib,json,subprocess,time,sys
import numpy as np
from scipy.interpolate import PchipInterpolator
D=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main(arm):
 assert arm in ('A','B')
 subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True)
 q=json.loads((D/'qualification.json').read_text());assert q['all_sources_pass'];res=[]
 for n,s in q['sources'].items():
    for z in s['selected']:
        p=D/'private'/f'{n}-{z["owner"]}-observed.npz';assert sha(p)==z['private_observed_known_input_sha256'];v=np.load(p);ids=v['observed_ids'];r=v['actual_six_ratios'];tt=v['query_t'];w=v['known_major_width'];assert len(ids)==len(r)==6 and len(w)==len(tt)==z['native_rows']
        st=time.process_time()
        ratio=PchipInterpolator(tt[ids],r)(tt)if arm=='A'else np.full(len(tt),np.median(r))
        pred=ratio*w;cpu=time.process_time()-st;assert np.isfinite(pred).all()and np.all(pred>0)
        assert np.all(ratio<=1+1e-12)
        p=D/'private'/f'{arm}-{n}-{z["owner"]}-predict.npz';np.savez_compressed(p,pred_minor=pred,predicted_ratio=ratio,observed_ids=ids,query_t=tt)
        e=np.abs(pred[ids]-v['actual_six_minor']);res.append({'source':n,'owner':z['owner'],'native_rows':len(tt),'ratio_data_controls':6 if arm=='A'else 1,'observed_anchor_RMS_mm':float(np.sqrt(np.mean(e**2))),'observed_anchor_max_mm':float(e.max()),'actual_candidate_CPU_seconds':cpu,'prediction_sha256':sha(p)})
 dump(D/f'candidate-{arm}.json',{'scope':'Actual same known source dense major chord lengths and same six original observed ratios; no withheld native minor read.','arm':arm,'ratio_data_controls_per_chart':6 if arm=='A'else 1,'actual_predictions':len(res),'actual_source_held_minor_reads':0,'rows':res})
 print(arm,len(res),'CPU',sum(z['actual_candidate_CPU_seconds']for z in res),flush=True)
if __name__=='__main__':main(sys.argv[1])
