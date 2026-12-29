"""One narrow fixed actual source donor W interpolation; no native source file access or hidden labels."""
import numpy as np,json,time,sys,hashlib
from pathlib import Path
D=Path(__file__).parent
FILES={'23':'348f0cb452661b0edf7947a63ab930ee48a0836d2d0d35ff4284278242e7fbf7','1':'5cc3e9a2059be3396f25072154bc553c3cdb322ab67cf2fa4e0807b85fb9720f','25':'e2fa8666cc26874d94ab86b29621198f395f1c3a4a902e547071ba1453a6cffb'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(mode):
 assert mode in ('A','B');res={}
 for k,h in FILES.items():
    p=D/'private'/f'Miry-imagine-anime-{k}-common.npz';assert sha(p)==h;z=np.load(p)
    t=z['t'];dr=z['donor_rows'];w=z['donor_W'];assert w.shape[:2]==(6,4)
    st=time.process_time()
    if mode=='A':
        v=w.mean(axis=1);b=np.stack([np.interp(t,t[dr],v[:,i])for i in range(w.shape[-1])],1);out=np.repeat(b[:,None,:],4,axis=1)
    else:out=np.stack([np.stack([np.interp(t,t[dr],w[:,j,i])for i in range(w.shape[-1])],1)for j in range(4)],axis=1)
    out/=out.sum(2,keepdims=True);out[dr]=w
    assert np.array_equal(out[dr],w)and np.min(out)>=0 and np.allclose(out.sum(2),1,rtol=0,atol=1e-12)
    q=D/'private'/f'{k}-pred-{mode}.npz';assert not q.exists();np.savez_compressed(q,W=out,donor_rows=dr)
    res[k]={'mode':mode,'source_common_sha256':h,'prediction_sha256':sha(q),'candidate_CPU_seconds':time.process_time()-st,'vector_controls':6 if mode=="A" else 24,'same_observed_donor_rows':24,'held_unknown_points':(len(t)-6)*4,'native_weight_accessor_reads':0,'nonnegative_normalized':True}
    print(k,mode,res[k],flush=True)
 (D/f'candidate-{mode}.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
